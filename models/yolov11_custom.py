"""
Custom YOLOv11 with Direction-Aware Dynamic Snake Convolution
Integrates DA-DSConv into YOLOv11 backbone for thin object detection.
"""

import torch
import torch.nn as nn
from ultralytics import YOLO
try:
    from ultralytics.nn.modules import Conv, C2f, SPPF, Detect
except:
    C2f = None
from models.da_dsconv import C2f_DADC, direction_consistency_loss


class YOLOv11_DADC(nn.Module):
    """
    YOLOv11 with Direction-Aware Dynamic Snake Convolution.
    Replaces selected C2f modules in the backbone with C2f_DADC.
    """
    def __init__(self, cfg='yolov11n.yaml', nc=1, pretrained=False):
        super().__init__()
        self.nc = nc
        
        # Load base YOLOv11 model
        try:
            self.base_model = YOLO('yolov11n.pt')
            print("Loaded YOLOv11n pretrained model")
        except Exception as e:
            print(f"Warning: Could not load yolov11n.pt, trying yolov8n.pt: {e}")
            self.base_model = YOLO('yolov8n.pt')
            print("Loaded YOLOv8n pretrained model as fallback")
        
        # Extract the underlying PyTorch model
        self.backbone = self.base_model.model
        
        # Replace specific C2f modules with C2f_DADC
        self._replace_c2f_modules()

        # Modify Detect head to match nc
        self._modify_detect_head()

        self.direction_losses = []
        
    def _replace_c2f_modules(self):
        """Replace selected C2f modules with C2f_DADC."""
        print("Replacing C2f modules with C2f_DADC...")
        
        try:
            if hasattr(self.backbone, 'model'):
                modules = self.backbone.model
            else:
                modules = list(self.backbone.children())
            
            replaced_count = 0
            for idx, module in enumerate(modules):
                module_name = module.__class__.__name__
                if 'C2f' in module_name or 'C2' in module_name:
                    if 4 <= idx <= 8:
                        try:
                            if hasattr(module, 'cv1'):
                                c1 = module.cv1.conv.in_channels if hasattr(module.cv1, 'conv') else module.cv1.in_channels
                                c2 = module.cv2.conv.out_channels if hasattr(module.cv2, 'conv') else module.cv2.out_channels
                            else:
                                continue
                            
                            n = len(module.m) if hasattr(module, 'm') else 1
                            new_module = C2f_DADC(c1=c1, c2=c2, n=n, shortcut=False, e=0.5)

                            # Copy ultralytics internal attributes from original module
                            if hasattr(module, 'i'):
                                new_module.i = module.i
                            if hasattr(module, 'f'):
                                new_module.f = module.f
                            if hasattr(module, 'type'):
                                new_module.type = module.type

                            modules[idx] = new_module
                            replaced_count += 1
                            print(f"  Replaced layer {idx}: {module_name} -> C2f_DADC")
                        except Exception as e:
                            print(f"  Could not replace layer {idx}: {e}")
                            continue
            
            if replaced_count == 0:
                print("  Warning: No C2f modules were replaced.")
            else:
                print(f"Module replacement complete! Replaced {replaced_count} modules.")

        except Exception as e:
            print(f"Warning: Could not replace C2f modules: {e}")

    def _modify_detect_head(self):
        """Modify the Detect head to output nc classes instead of 80."""
        if hasattr(self.backbone, 'model'):
            modules = self.backbone.model
        else:
            modules = list(self.backbone.children())

        for idx, m in enumerate(modules):
            if m.__class__.__name__ == 'Detect':
                old_nc = m.nc
                m.nc = self.nc
                # Rebuild the classification conv layers (cv3) for new nc
                # cv3 is a ModuleList, one per detection scale
                # Each cv3[i] is a Sequential ending with Conv2d(..., nc, 1)
                if hasattr(m, 'cv3'):
                    for i, cv3_seq in enumerate(m.cv3):
                        # Find the last Conv2d in the sequential
                        layers = list(cv3_seq.children()) if hasattr(cv3_seq, 'children') else [cv3_seq]
                        # The last layer's output should be changed from old_nc to nc
                        last = layers[-1]
                        if hasattr(last, 'conv'):
                            # ultralytics Conv wrapper
                            in_ch = last.conv.in_channels
                            m.cv3[i][-1] = nn.Conv2d(in_ch, self.nc, 1)
                        elif isinstance(last, nn.Conv2d):
                            in_ch = last.in_channels
                            m.cv3[i][-1] = nn.Conv2d(in_ch, self.nc, 1)

                # Update no (total outputs per anchor = 4 + nc)
                m.no = self.nc + m.reg_max * 4 if hasattr(m, 'reg_max') else self.nc + 4
                print(f"  Modified Detect head: nc {old_nc} -> {self.nc}")
                break
    
    def forward(self, x, targets=None):
        """Forward pass - manually run through each layer to avoid ultralytics internal loss."""
        self.direction_losses = []

        if hasattr(self.backbone, 'model'):
            modules = self.backbone.model
        else:
            modules = list(self.backbone.children())

        # Run through each layer manually (like ultralytics _predict_once)
        y = []  # outputs cache
        for m in modules:
            # Handle input from previous layers
            if hasattr(m, 'f'):
                if isinstance(m.f, int):
                    xi = y[m.f] if m.f != -1 else x
                else:
                    xi = [y[j] if j != -1 else x for j in m.f]
            else:
                xi = x

            # Detect head: skip its loss computation in training, just get raw output
            if m.__class__.__name__ == 'Detect':
                # In training mode, run detect in eval-like mode to get predictions
                old_training = m.training
                m.training = False
                try:
                    x = m(xi)
                finally:
                    m.training = old_training
            else:
                if isinstance(xi, list):
                    x = m(xi)
                else:
                    x = m(xi)

            # Cache output
            y.append(x if hasattr(m, 'i') and m.i in self._get_save_indices() else None)

            # Collect direction predictions from C2f_DADC modules
            if isinstance(m, C2f_DADC) and hasattr(m, 'directions'):
                self.direction_losses.extend(m.directions)

        return x

    def _get_save_indices(self):
        """Get layer indices whose outputs need to be saved (used by later layers)."""
        if not hasattr(self, '_save_cache'):
            save = set()
            if hasattr(self.backbone, 'model'):
                modules = self.backbone.model
            else:
                modules = list(self.backbone.children())
            for m in modules:
                if hasattr(m, 'f'):
                    f = m.f if isinstance(m.f, list) else [m.f]
                    for fi in f:
                        if fi >= 0:
                            save.add(fi)
            self._save_cache = save
        return self._save_cache
    
    def compute_direction_loss(self, target_directions):
        """Compute direction consistency loss."""
        if len(self.direction_losses) == 0:
            return torch.tensor(0.0)
        return direction_consistency_loss(self.direction_losses, target_directions)
    
    def set_train_mode(self):
        """Set model to training mode without calling .train()"""
        self.training = True
        if hasattr(self.backbone, 'training'):
            self.backbone.training = True
        for module in self.modules():
            module.training = True
    
    def set_eval_mode(self):
        """Set model to eval mode without calling .eval()"""
        self.training = False
        if hasattr(self.backbone, 'training'):
            self.backbone.training = False
        for module in self.modules():
            module.training = False


def create_model(cfg='yolov11n.yaml', nc=1, pretrained=False):
    """Factory function to create YOLOv11_DADC model."""
    model = YOLOv11_DADC(cfg=cfg, nc=nc, pretrained=pretrained)
    return model


if __name__ == "__main__":
    print("Testing YOLOv11_DADC model...")
    
    try:
        model = create_model(nc=1, pretrained=False)
        print("Model created successfully!")
        
        x = torch.randn(1, 3, 640, 640)
        output = model(x)
        print(f"Output shape: {output.shape if isinstance(output, torch.Tensor) else 'Multiple outputs'}")
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
    except Exception as e:
        print(f"Error: {e}")
