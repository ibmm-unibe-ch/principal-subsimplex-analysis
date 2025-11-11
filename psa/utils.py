import matplotlib.pyplot as plt

from .node import PSANode
from .estimator import PSA

def plot_psa_tree(
    psa: PSA,
    root: PSANode|None=None, 
    ax=None, 
    x=0.5, 
    y=1.0, 
    dx=0.2, 
    dy=0.12, 
    level=0, 
    draw_links=True,
    max_level: int|None = None  # <-- New parameter
):
    """
    Recursively plots a PSA tree using matplotlib only.
    Adapted for the new PSANode class structure.

    Parameters
    ----------
    psa : PSA
        PSA hierarchy.
    ax : plt.Axes, optional
        Matplotlib axis to draw on.
    x, y : float
        Coordinates of current node.
    dx, dy : float
        Horizontal and vertical spacing between levels.
    level : int
        Current depth level (for layout scaling).
    draw_links : bool
        Whether to draw connecting lines between nodes.
    max_level : int, optional
        The maximum depth to plot. Nodes at this level
        will be drawn, but not their children.
    """
    if root is None:
        root = psa.root_node_

    # Create a figure if not already provided
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_axis_off()
        ax.set_title("PSA Hierarchical Tree", fontsize=14, fontweight="bold")

    # Detect leaf node using the class method
    is_leaf = root.is_leaf()
    
    # Node appearance
    color = "#4682B4" if not is_leaf else "#4CAF50"  # blue for merges, green for leaves
    size = 10 if not is_leaf else 200

    # Draw node
    ax.scatter(x, y, s=size, c=color, edgecolor="white", zorder=3)

    # Text label
    if is_leaf:
        ax.text(x, y + 0.02, f"{root.id}", ha="center", va="bottom", fontsize=12, color="black")

    # If node has children, recursively plot them
    if not is_leaf:
        
        # Only recurse if we haven't hit the max_level
        if max_level is None or level < max_level:
            left_x = x - dx / (2 ** level)
            right_x = x + dx / (2 ** level)
            child_y = y - dy

            if draw_links:
                ax.plot([x, left_x], [y, child_y], c="gray", lw=1)
                ax.plot([x, right_x], [y, child_y], c="gray", lw=1)

            # Recurse on children
            plot_psa_tree(
                psa, root.left, ax=ax, x=left_x, y=child_y, 
                dx=dx, dy=dy, level=level + 1, max_level=max_level
            )
            plot_psa_tree(
                psa, root.right, ax=ax, x=right_x, y=child_y, 
                dx=dx, dy=dy, level=level + 1, max_level=max_level
            )

    # Show at the end
    if level == 0:
        ax.invert_yaxis()
        plt.tight_layout()
        plt.show()
