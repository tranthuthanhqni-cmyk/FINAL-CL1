import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Confusion matrix data
cm = np.array([[4362, 1647],
               [1398, 4593]])
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
annot = np.empty_like(cm, dtype=object)
for i in range(2):
    for j in range(2):
        annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]:.2f})"

plt.figure(figsize=(7, 7))
sns.heatmap(cm_norm,
            annot=annot,
            fmt='',
            cmap='Blues',
            cbar=True,
            xticklabels=[0, 1],
            yticklabels=[0, 1],
            square=True,
            annot_kws={"size": 11})
plt.ylabel('true label', fontsize=12)
plt.xlabel('predicted label', fontsize=12)
plt.title('Confusion Matrix', fontsize=16)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')

# ROC curve data
fpr = np.array([0.0, 0.2, 0.6, 1.0])
tpr = np.array([0.0, 0.75, 0.85, 1.0])
auc = 0.75

plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='#FF8C00', linewidth=3, label=f'ROC curve (area = {auc:.2f})')
plt.title('ROC CURVE', fontsize=18, fontweight='bold')
plt.xlabel('False Positive Rate', fontsize=14)
plt.ylabel('True Positive Rate', fontsize=14)
plt.xlim(0.0, 1.0)
plt.ylim(0.0, 1.0)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.legend(loc='lower right', fontsize=12, frameon=True)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150, bbox_inches='tight')

plt.show()
