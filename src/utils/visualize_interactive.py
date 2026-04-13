import plotly.graph_objects as go
import torch
import numpy as np
import sys
import os

sys.path.append(os.getcwd())

def visualize_interactive_plotly(tensor: torch.Tensor, targets: dict, title: str = "Interactive 3D PointCloud", xyz_scale: float = 1.0):
    """
    Renders an interactive 3D plot using Plotly.
    Plotly handles aspect ratios much better than matplotlib, preventing the 'squished' look.
    """
    xyz = tensor[3:].cpu().numpy()  # (3, H, W)
    points = xyz.transpose(1, 2, 0).reshape(-1, 3)
    
    # Filter points
    mask = np.linalg.norm(points, axis=1) > 0.05
    points = points[mask]
    
    fig = go.Figure()
    
    # Add point cloud
    fig.add_trace(go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode='markers',
        marker=dict(
            size=1.5,
            color=points[:, 2], # Color by depth
            colorscale='Viridis',
            opacity=0.8
        ),
        name='Point Cloud'
    ))
    
    # Add bounding boxes
    if 'original_corners' in targets:
        bboxes = targets['original_corners'].cpu().numpy() / xyz_scale
        
        # 3D Bounding box edges mapping
        lines = [
            [0, 1], [1, 2], [2, 3], [3, 0], # Bottom
            [4, 5], [5, 6], [6, 7], [7, 4], # Top
            [0, 4], [1, 5], [2, 6], [3, 7]  # Pillars
        ]
        
        for bbox in bboxes:
            edge_x, edge_y, edge_z = [], [], []
            for u, v in lines:
                edge_x.extend([bbox[u, 0], bbox[v, 0], None])
                edge_y.extend([bbox[u, 1], bbox[v, 1], None])
                edge_z.extend([bbox[u, 2], bbox[v, 2], None])
                
            fig.add_trace(go.Scatter3d(
                x=edge_x, y=edge_y, z=edge_z,
                mode='lines',
                line=dict(color='red', width=4),
                name='BBox',
                showlegend=False
            ))

    # Force the strict aspect ratio to True data space proportions to avoid squishing
    fig.update_layout(
        title=title,
        scene=dict(
            aspectmode='data', # <--- THIS is what prevents squishing
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z'
        ),
        margin=dict(r=0, l=0, b=0, t=40)
    )
    
    return fig

if __name__ == "__main__":
    from src.data.dataset import BoundingBox3DDataset
    from src.data.transforms import ModelPreprocessing
    
    dataset = BoundingBox3DDataset("dl_challenge")
    tensor, target = dataset[0]
    
    # Showcase preprocessed
    preprocessor = ModelPreprocessing(xyz_scale=1.5)
    pre_tensor = preprocessor(tensor.unsqueeze(0))[0]
    
    print("Generating Interactive Plotly rendering...")
    fig = visualize_interactive_plotly(pre_tensor, target, xyz_scale=1.5)
    
    # Save to interactive HTML
    output_file = "interactive_3d_render.html"
    fig.write_html(output_file)
    print(f"Render complete! Open {output_file} in your browser to inspect without matplotlib squishing.")
