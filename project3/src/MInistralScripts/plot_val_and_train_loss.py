import numpy as np
from matplotlib import pyplot as plt

train_loss = np.array([0.2565, 0.2057, 0.128, 0.064, 0.0334])
val_loss = np.array([0.27451008558273315, 0.2706996202468872, 0.2860015034675598, 0.3154800236225128, 0.337534099817276])
epoch = np.array([i for i in range(1, 6)])

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(epoch, train_loss, color='blue', linestyle='-', marker='o', label='Train Loss')
ax.plot(epoch, val_loss, color='red', linestyle='-', marker='o', label='Val Loss')

ax.set_title('Train and Val Loss x Epoch')
ax.set_xlabel('Epoch')
ax.set_ylabel('Value')
ax.set_xticks(epoch)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend()

fig.tight_layout()
fig.savefig('/petrobr/parceirosbr/home/joao.frare/workspace/nlp/outputs/loss_curve.png', dpi=300, bbox_inches='tight')
plt.close(fig)