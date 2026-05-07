import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import os
from typing import Dict, Any, Optional, Tuple, Union
from models.pymaf_net_before import BiLinear  # 添加BiLinear的导入



class HMRLayer(nn.Module):
    """
    HMR (Human Mesh Recovery) Layer with configurable binarization and optimization features.
    
    This module supports:
    - Configurable binarization for weight and activation
    - Orthogonal projection for dimension transformation
    - Group EMA (Exponential Moving Average) for entropy calculation
    - Iterative refinement with different precision levels
    """
    
    def __init__(self, feat_dim: int, specs_dict: Dict[str, int], test_num: int, 
                 config: Optional[Dict[str, Any]] = None, config_path: str = 'configs/hmr_config.yaml'):
        """
        Initialize HMR Layer.
        
        Args:
            feat_dim: Feature dimension
            specs_dict: Dictionary mapping parameter names to their dimensions
            test_num: Test configuration number
            config: Additional configuration dictionary
            config_path: Path to YAML configuration file
        """
        super().__init__()
        
        # Load and merge configurations
        self.config = self._merge_configs(config_path, test_num, config)
        
        # Initialize components based on configuration
        self._init_components(feat_dim, specs_dict)
    
    def _merge_configs(self, config_path: str, test_num: int, 
                       user_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge YAML config, user config, and default config."""
        default_config = {
            'binarize': False,
            'keep_first_precision': False,
            'keep_last_precision': False,
            'orthogonal_projector': False,
            'multi_num': {'pose': 1, 'shape': 1, 'cam': 1},
            'group_ema': False,
            'n_iter': 1,
            'mid_dim': 1024,  # Add default mid_dim
        }
        
        yaml_config = self._load_yaml_config(config_path, test_num)
        user_config = user_config or {}
        
        # Merge configurations with priority: user_config > yaml_config > default_config
        merged_config = {**default_config, **yaml_config, **user_config}
        
        # Validate configuration
        self._validate_config(merged_config)
        
        return merged_config
    
    def _validate_config(self, config: Dict[str, Any]) -> None:
        """Validate configuration parameters."""
        required_keys = ['mid_dim', 'n_iter']
        for key in required_keys:
            if key not in config:
                raise ValueError(f"Missing required config key: {key}")
        
        if config['n_iter'] < 1:
            raise ValueError("n_iter must be at least 1")
        
        if config['mid_dim'] <= 0:
            raise ValueError("mid_dim must be positive")
    
    def _init_components(self, feat_dim: int, specs_dict: Dict[str, int]) -> None:
        """Initialize network components."""
        # Set basic attributes
        self.Linear = BiLinear if self.config['binarize'] else nn.Linear
        self.keep_first_precision = self.config['keep_first_precision']
        self.keep_last_precision = self.config['keep_last_precision']
        self.mid_dim = self.config['mid_dim']
        self.multi_num = self.config['multi_num']
        self.feat_dim = feat_dim
        self.specs_dict = specs_dict.copy()  # Create a copy to avoid modifying original
        self.n_iter = self.config['n_iter']
        
        # Initialize optional components
        self.orthogonal_projector = nn.ModuleDict()
        self.group_ema = nn.ModuleDict()
        self.entropy_dict = {}
        
        # Setup orthogonal projectors if enabled
        if self.config['orthogonal_projector']:
            self._setup_orthogonal_projectors()
        
        # Setup group EMA if enabled
        if self.config['group_ema']:
            self._setup_group_ema()
        
        # Calculate dimensions and build networks
        self._build_networks()
    
    def _setup_orthogonal_projectors(self) -> None:
        """Setup orthogonal projectors for each parameter."""
        for key, vec_size in self.specs_dict.items():
            out_dim = self.multi_num.get(key, 1) * vec_size
            self.orthogonal_projector[key] = OrthogonalProjector(
                in_dim=vec_size, 
                out_dim=out_dim
            )
            self.specs_dict[key] = out_dim
    
    def _setup_group_ema(self) -> None:
        """Setup group EMA for each parameter."""
        for key, vec_size in self.specs_dict.items():
            self.group_ema[key] = GroupEMA(vec_size)
    
    def _build_networks(self) -> None:
        """Build the neural network components."""
        vector_dim = sum(self.specs_dict.values())
        hmr_dim = self.feat_dim + vector_dim
        
        # Build refine layers
        self._build_refine_layers(hmr_dim)
        
        # Build decoders
        self._build_decoders()
        
        # Initialize weights
        self.init_weights()
    
    def _build_refine_layers(self, hmr_dim: int) -> None:
        """Build refine layers with different precision options."""
        # Standard refine layer (binarized or full precision)
        self.refine = nn.Sequential(
            self.Linear(hmr_dim, self.mid_dim),

            nn.Dropout(),
            self.Linear(self.mid_dim, self.mid_dim),

            nn.Dropout(),
        )
        
        # First iteration refine layer (can be full precision)
        first_layer = nn.Linear(hmr_dim, self.mid_dim) if self.keep_first_precision else self.Linear(hmr_dim, self.mid_dim)
        self.refine_first = nn.Sequential(
            first_layer,

            nn.Dropout(),
            self.Linear(self.mid_dim, self.mid_dim),

            nn.Dropout(),
        )
    
    def _build_decoders(self) -> None:
        """Build decoder layers."""
        decoders = {}
        bidecoders = {}
        
        for key, vec_size in self.specs_dict.items():
            # Full precision decoders for final iteration
            decoders[key] = nn.Linear(self.mid_dim, vec_size) if self.keep_last_precision else self.Linear(self.mid_dim, vec_size)
            # Binarized decoders for intermediate iterations
            bidecoders[key] = self.Linear(self.mid_dim, vec_size)
        
        self.decoders = nn.ModuleDict(decoders)
        self.bidecoders = nn.ModuleDict(bidecoders)
    
    def ema_entropy(self) -> Optional[Dict[str, torch.Tensor]]:
        """Get EMA entropy values if group_ema is enabled."""
        return self.entropy_dict if self.config['group_ema'] else None

    def init_weights(self) -> None:
        """Initialize decoder weights using Xavier uniform initialization."""
        for key, decoder in self.decoders.items():
            nn.init.xavier_uniform_(decoder.weight, gain=0.01)
        for key, decoder in self.bidecoders.items():
            nn.init.xavier_uniform_(decoder.weight, gain=0.01)

    def forward(self, feat: torch.Tensor, init_vector_dict: 'VectorDict') -> 'VectorDict':
        """
        Forward pass with iterative refinement.
        
        Args:
            feat: Input features
            init_vector_dict: Initial parameter dictionary
            
        Returns:
            Refined parameter dictionary
        """
        pred_vector_dict = init_vector_dict
        
        for i in range(self.n_iter):
            # Apply orthogonal projection if enabled
            if self.config['orthogonal_projector']:
                pred_vector_dict = self._apply_orthogonal_projection(pred_vector_dict)
            
            # Apply group EMA if enabled
            if self.config['group_ema']:
                pred_vector_dict = self._apply_group_ema(pred_vector_dict)
            
            # Concatenate features and vectors
            vectors = list(pred_vector_dict.values())
            xc = torch.cat([feat] + vectors, dim=1)
            
            # Apply refine layers with appropriate precision
            xc = self._apply_refine_layers(xc, i)
            
            # Apply decoders with appropriate precision
            decoder_dict = self.decoders if i == self.n_iter - 1 else self.bidecoders
            pred_vector_dict = self._apply_decoders(xc, pred_vector_dict, decoder_dict)
            
            # Apply inverse orthogonal projection if enabled
            if self.config['orthogonal_projector']:
                pred_vector_dict = self._apply_inverse_orthogonal_projection(pred_vector_dict)
        
        # Validate output
        pred_vector_dict.has_invalid()
        return pred_vector_dict
    
    def _apply_orthogonal_projection(self, vector_dict: 'VectorDict') -> 'VectorDict':
        """Apply orthogonal projection to all vectors."""
        for key, vector in vector_dict.items():
            vector_dict[key] = self.orthogonal_projector[key].encode(vector)
        return vector_dict
    
    def _apply_inverse_orthogonal_projection(self, vector_dict: 'VectorDict') -> 'VectorDict':
        """Apply inverse orthogonal projection to all vectors."""
        for key, vector in vector_dict.items():
            vector_dict[key] = self.orthogonal_projector[key].decode(vector)
        return vector_dict
    
    def _apply_group_ema(self, vector_dict: 'VectorDict') -> 'VectorDict':
        """Apply group EMA to all vectors."""
        for key, vector in vector_dict.items():
            vector_dict[key], self.entropy_dict[key] = self.group_ema[key](vector)
        return vector_dict
    
    def _apply_refine_layers(self, xc: torch.Tensor, iteration: int) -> torch.Tensor:
        """Apply refine layers with appropriate precision."""
        if iteration == 0:  # First iteration
            return self.refine_first(xc)
        else:  # Subsequent iterations
            return self.refine(xc)
    
    def _apply_decoders(self, xc: torch.Tensor, vector_dict: 'VectorDict', 
                       decoder_dict: nn.ModuleDict) -> 'VectorDict':
        """Apply decoder layers and update vectors."""
        for key, decoder in decoder_dict.items():
            delta = decoder(xc)
            vector_dict.overwrite(key, delta + vector_dict[key])
        return vector_dict
        
    def _load_yaml_config(self, config_path: str, test_num: int) -> Dict[str, Any]:
        """Load YAML configuration file."""
        try:
            if not os.path.exists(config_path):
                print(f"警告: 配置文件 {config_path} 不存在，使用默认配置")
                return {}
            
            with open(config_path, 'r', encoding='utf-8') as f:
                yaml_data = yaml.safe_load(f)
                config_key = f'test{test_num}'
                return yaml_data.get(config_key, {})
                
        except Exception as e:
            print(f"警告: 加载配置文件时出错: {e}，使用默认配置")
            return {}


class VectorDict(dict):
    """Custom dictionary class with additional methods for vector operations."""
    
    def overwrite(self, key: str, value: torch.Tensor) -> None:
        """Overwrite dictionary value."""
        self[key] = value
    
    def has_invalid(self) -> bool:
        """Check for invalid values (placeholder implementation)."""
        return False
        
class BiLinear(torch.nn.Linear):
    """
    Binary Linear layer with straight-through estimator for gradient approximation.
    
    This layer implements binary weight and activation quantization with
    straight-through estimator to maintain gradient flow during training.
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True, 
                 binary_act: bool = True):
        """
        Initialize binary linear layer.
        
        Args:
            in_features: Input feature dimension
            out_features: Output feature dimension
            bias: Whether to use bias
            binary_act: Whether to use binary activation
        """
        super(BiLinear, self).__init__(in_features, out_features, bias=bias)
        self.binary_act = binary_act

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with binary quantization.
        
        Args:
            input: Input tensor
            
        Returns:
            Binary quantized output
        """
        # Binary activation with straight-through estimator
        x = input
        out_forward = torch.sign(input)
        
        # Create masks for different regions
        mask1 = x < -1
        mask2 = x < 0
        mask3 = x < 1
        
        # Apply piecewise linear approximation
        out1 = (-1) * mask1.type(torch.float32) + (x*x + 2*x) * (1-mask1.type(torch.float32))
        out2 = out1 * mask2.type(torch.float32) + (-x*x + 2*x) * (1-mask2.type(torch.float32))
        out3 = out2 * mask3.type(torch.float32) + 1 * (1- mask3.type(torch.float32))
        
        # Straight-through estimator for activation
        input = out_forward.detach() - out3.detach() + out3
        
        # Binary weight quantization with scaling
        real_weights = self.weight
        scaling_factor = torch.mean(abs(real_weights), dim=1, keepdim=True)
        scaling_factor = scaling_factor.detach()
        
        # Binary weights with straight-through estimator
        binary_weights_no_grad = scaling_factor * torch.sign(real_weights)
        clipped_weights = torch.clamp(real_weights, -1.0, 1.0)
        binary_weights = binary_weights_no_grad.detach() - clipped_weights.detach() + clipped_weights
        
        # Linear transformation
        output = F.linear(input, binary_weights)
        
        return output


class OrthogonalProjector(nn.Module):
    """
    Orthogonal projection module for dimension transformation.
    
    Performs standardization + orthogonal dimension expansion and inverse transformation.
    """
    
    def __init__(self, in_dim: int, out_dim: int, device: Optional[torch.device] = None, 
                 eps: float = 1e-6):
        """
        Initialize orthogonal projector.
        
        Args:
            in_dim: Input dimension
            out_dim: Output dimension
            device: Device for computation
            eps: Small value for numerical stability
        """
        super().__init__()
        
        # Generate fixed orthogonal matrix
        q, _ = torch.linalg.qr(torch.randn(out_dim, in_dim, device=device or 'cpu'))
        self.register_buffer('Q', q)  # [out_dim, in_dim]
        
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.eps = eps

    def encode(self, x: torch.Tensor, return_stat: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Encode input tensor with standardization and orthogonal projection.
        
        Args:
            x: Input tensor [B, in_dim]
            return_stat: Whether to return statistics
            
        Returns:
            Encoded tensor [B, out_dim] or tuple with statistics
        """
        # Standardization
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True) + self.eps
        x_norm = (x - mean) / std
        
        # Orthogonal projection
        x_high = torch.matmul(x_norm, self.Q.T)
        
        if return_stat:
            return x_high, mean, std
        else:
            return torch.matmul(x, self.Q.T)

    def decode(self, x_high: torch.Tensor, mean: Optional[torch.Tensor] = None, 
               std: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Decode tensor with inverse orthogonal projection and optional destandardization.
        
        Args:
            x_high: High-dimensional tensor [B, out_dim]
            mean: Mean for destandardization
            std: Standard deviation for destandardization
            
        Returns:
            Decoded tensor [B, in_dim]
        """
        # Inverse orthogonal projection
        x_rec = torch.matmul(x_high, self.Q)
        
        # Destandardization if statistics provided
        if mean is not None and std is not None:
            x_rec = x_rec * std + mean
            
        return x_rec


class GroupEMA(nn.Module):
    """
    Group Exponential Moving Average module for entropy calculation.
    """
    
    def __init__(self, dim: int, learnable: bool = True):
        """
        Initialize GroupEMA.
        
        Args:
            dim: Dimension of the input
            learnable: Whether delta is learnable parameter
        """
        super().__init__()
        
        if learnable:
            self.delta = nn.Parameter(torch.zeros(dim))
        else:
            self.delta = None
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with binary quantization and entropy calculation.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (binary_tensor, entropy)
        """
        # Determine threshold
        if self.delta is not None:
            delta_star = self.delta
        else:
            delta_star = x.median(dim=0, keepdim=True)[0]
        
        # Binary quantization
        binary = torch.sign(x - delta_star)
        
        # Calculate entropy
        p_pos = (binary > 0).float().mean()
        p_neg = 1 - p_pos
        eps = 1e-6
        entropy = -(p_pos * torch.log2(p_pos + eps) + p_neg * torch.log2(p_neg + eps))
        
        return binary, entropy