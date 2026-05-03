"""
可视化模块
用于实现混淆矩阵热力图、ROC曲线、PR曲线、特征系数条形图
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, 
    precision_recall_curve, average_precision_score
)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
# 设置样式
plt.style.use('seaborn-v0_8-whitegrid')


class Visualizer:
    """数据可视化类"""
    
    def __init__(self, figsize=(12, 8), dpi=100):
        """
        初始化可视化器
        
        Args:
            figsize (tuple): 图像大小
            dpi (int): 图像分辨率
        """
        self.figsize = figsize
        self.dpi = dpi
    
    def plot_confusion_matrix_heatmap(self, y_true, y_pred, 
                                        class_names=['恶性', '良性'],
                                        title='混淆矩阵热力图',
                                        cmap='Blues',
                                        normalize=False,
                                        save_path=None):
        """
        绘制混淆矩阵热力图
        
        Args:
            y_true (np.ndarray): 真实标签
            y_pred (np.ndarray): 预测标签
            class_names (list): 类别名称
            title (str): 图像标题
            cmap (str): 颜色映射
            normalize (bool): 是否归一化
            save_path (str, optional): 保存路径
        
        Returns:
            matplotlib.figure.Figure: 图像对象
        """
        print("=" * 60)
        print("绘制混淆矩阵热力图")
        print("=" * 60)
        
        # 计算混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
        else:
            fmt = 'd'
        
        # 创建图形
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 绘制热力图
        sns.heatmap(cm, annot=True, fmt=fmt, cmap=cmap,
                    xticklabels=class_names,
                    yticklabels=class_names,
                    ax=ax,
                    cbar_kws={'label': '样本数量'},
                    annot_kws={'size': 14, 'weight': 'bold'})
        
        # 设置标签和标题
        ax.set_xlabel('预测标签', fontsize=12, fontweight='bold')
        ax.set_ylabel('真实标签', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        # 设置刻度标签
        ax.tick_params(axis='both', labelsize=11)
        
        # 添加解释文本
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        explanation = f"""
混淆矩阵解释:
- 真阴性 (TN): {tn} - 正确预测为恶性
- 假阳性 (FP): {fp} - 错误预测为良性（误诊）
- 假阴性 (FN): {fn} - 错误预测为恶性（漏诊，更严重）
- 真阳性 (TP): {tp} - 正确预测为良性
"""
        print(explanation)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ 图像已保存至: {save_path}")
        
        plt.show()
        print("=" * 60)
        
        return fig
    
    def plot_roc_curve(self, y_true, y_pred_proba,
                        title='ROC曲线',
                        color='darkorange',
                        save_path=None):
        """
        绘制ROC曲线并标注AUC值
        
        Args:
            y_true (np.ndarray): 真实标签
            y_pred_proba (np.ndarray): 预测概率（正类概率）
            title (str): 图像标题
            color (str): 曲线颜色
            save_path (str, optional): 保存路径
        
        Returns:
            matplotlib.figure.Figure: 图像对象
        """
        print("=" * 60)
        print("绘制ROC曲线")
        print("=" * 60)
        
        # 计算ROC曲线
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        print(f"AUC值: {roc_auc:.4f}")
        print(f"ROC曲线解释:")
        print(f"- AUC = 1.0: 完美分类器")
        print(f"- AUC = 0.8-0.9: 优秀分类器")
        print(f"- AUC = 0.7-0.8: 良好分类器")
        print(f"- AUC = 0.5: 随机分类器")
        
        # 创建图形
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 绘制ROC曲线
        ax.plot(fpr, tpr, color=color, lw=3,
                label=f'ROC曲线 (AUC = {roc_auc:.4f})')
        
        # 绘制随机线
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='随机分类器 (AUC = 0.5)')
        
        # 设置轴范围和标签
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('假阳性率 (FPR)', fontsize=12, fontweight='bold')
        ax.set_ylabel('真阳性率 (TPR)', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='lower right', fontsize=11)
        
        # 设置网格
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ 图像已保存至: {save_path}")
        
        plt.show()
        print("=" * 60)
        
        return fig
    
    def plot_pr_curve(self, y_true, y_pred_proba,
                       title='PR曲线 (精确率-召回率曲线)',
                       color='green',
                       save_path=None):
        """
        绘制PR曲线（精确率-召回率曲线）
        
        Args:
            y_true (np.ndarray): 真实标签
            y_pred_proba (np.ndarray): 预测概率（正类概率）
            title (str): 图像标题
            color (str): 曲线颜色
            save_path (str, optional): 保存路径
        
        Returns:
            matplotlib.figure.Figure: 图像对象
        """
        print("=" * 60)
        print("绘制PR曲线")
        print("=" * 60)
        
        # 计算PR曲线
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = average_precision_score(y_true, y_pred_proba)
        
        # 计算F1最大值
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        best_idx = np.argmax(f1_scores)
        best_f1 = f1_scores[best_idx]
        best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        
        print(f"平均精确率 (AP): {avg_precision:.4f}")
        print(f"最佳F1分数: {best_f1:.4f} (阈值: {best_threshold:.4f})")
        print(f"PR曲线解释:")
        print(f"- 适用于不平衡数据集")
        print(f"- 曲线越靠近右上角，模型性能越好")
        
        # 创建图形
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 绘制PR曲线
        ax.plot(recall, precision, color=color, lw=3,
                label=f'PR曲线 (AP = {avg_precision:.4f})')
        
        # 绘制最佳F1点
        ax.scatter(recall[best_idx], precision[best_idx], color='red', s=100, zorder=5,
                   label=f'最佳F1点 (F1={best_f1:.4f})')
        
        # 绘制随机线（基于类别比例）
        positive_ratio = np.sum(y_true) / len(y_true)
        ax.axhline(y=positive_ratio, color='navy', lw=2, linestyle='--',
                   label=f'随机分类器 (正类比例 = {positive_ratio:.2f})')
        
        # 设置轴范围和标签
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('召回率 (Recall)', fontsize=12, fontweight='bold')
        ax.set_ylabel('精确率 (Precision)', fontsize=12, fontweight='bold')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='lower left', fontsize=11)
        
        # 设置网格
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ 图像已保存至: {save_path}")
        
        plt.show()
        print("=" * 60)
        
        return fig
    
    def plot_top_features_bar(self, feature_importance, top_n=5,
                               title='特征重要性条形图 (前5个最重要特征)',
                               color_positive='#2ECC71',
                               color_negative='#E74C3C',
                               save_path=None):
        """
        绘制影响最大的前N个特征的系数条形图（明确显示正负方向）
        
        Args:
            feature_importance (pd.DataFrame): 特征重要性DataFrame，包含feature和coefficient列
            top_n (int): 显示前N个特征
            title (str): 图像标题
            color_positive (str): 正系数颜色
            color_negative (str): 负系数颜色
            save_path (str, optional): 保存路径
        
        Returns:
            matplotlib.figure.Figure: 图像对象
        """
        print("=" * 60)
        print(f"绘制前 {top_n} 个最重要特征的系数条形图")
        print("=" * 60)
        
        # 获取前N个特征
        top_features = feature_importance.head(top_n).copy()
        
        # 准备绘图数据
        features = top_features['feature'].values
        coefficients = top_features['coefficient'].values
        
        # 确定颜色
        colors = [color_positive if c > 0 else color_negative for c in coefficients]
        
        print(f"前 {top_n} 个最重要特征:")
        for i, (feat, coef) in enumerate(zip(features, coefficients), 1):
            direction = "正相关 (+)" if coef > 0 else "负相关 (-)"
            print(f"  {i}. {feat}: {coef:.4f} ({direction})")
        
        # 创建图形
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)
        
        # 绘制水平条形图
        y_pos = np.arange(len(features))
        bars = ax.barh(y_pos, coefficients, color=colors, edgecolor='black', linewidth=1.5)
        
        # 设置y轴标签
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=11)
        
        # 反转y轴，使最重要的特征在顶部
        ax.invert_yaxis()
        
        # 添加垂直线在x=0处
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5, alpha=0.7)
        
        # 在条形上添加数值标签
        for bar, coef in zip(bars, coefficients):
            width = bar.get_width()
            align = 'left' if width > 0 else 'right'
            x_pos = width + (0.05 if width > 0 else -0.05) * max(np.abs(coefficients))
            ax.text(x_pos, bar.get_y() + bar.get_height()/2,
                    f'{coef:.4f}',
                    ha=align, va='center', fontsize=11, fontweight='bold')
        
        # 设置标题和标签
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('系数值 (Coefficient)', fontsize=12, fontweight='bold')
        
        # 添加图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=color_positive, edgecolor='black', label='正相关 (增加良性概率)'),
            Patch(facecolor=color_negative, edgecolor='black', label='负相关 (增加恶性概率)')
        ]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=11)
        
        # 设置网格
        ax.grid(True, alpha=0.3, axis='x')
        
        print("\n特征系数解释:")
        print("- 正系数: 特征值增加 → 良性概率增加")
        print("- 负系数: 特征值增加 → 恶性概率增加")
        print("- 系数绝对值越大，特征影响越大")
        print("=" * 60)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ 图像已保存至: {save_path}")
        
        plt.show()
        
        return fig
    
    def plot_all(self, y_true, y_pred, y_pred_proba, feature_importance,
                 class_names=['恶性', '良性'], top_n=5, save_dir=None):
        """
        绘制所有可视化图表
        
        Args:
            y_true (np.ndarray): 真实标签
            y_pred (np.ndarray): 预测标签
            y_pred_proba (np.ndarray): 预测概率
            feature_importance (pd.DataFrame): 特征重要性
            class_names (list): 类别名称
            top_n (int): 前N个特征
            save_dir (str, optional): 保存目录
        
        Returns:
            dict: 包含所有图像的字典
        """
        import os
        
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        figures = {}
        
        # 1. 混淆矩阵热力图
        save_path = os.path.join(save_dir, 'confusion_matrix.png') if save_dir else None
        figures['confusion_matrix'] = self.plot_confusion_matrix_heatmap(
            y_true, y_pred, class_names,
            title='混淆矩阵热力图 - 乳腺癌良恶性分类',
            save_path=save_path
        )
        
        # 2. ROC曲线
        save_path = os.path.join(save_dir, 'roc_curve.png') if save_dir else None
        figures['roc_curve'] = self.plot_roc_curve(
            y_true, y_pred_proba,
            title='ROC曲线 - 乳腺癌良恶性分类',
            save_path=save_path
        )
        
        # 3. PR曲线
        save_path = os.path.join(save_dir, 'pr_curve.png') if save_dir else None
        figures['pr_curve'] = self.plot_pr_curve(
            y_true, y_pred_proba,
            title='PR曲线 - 乳腺癌良恶性分类',
            save_path=save_path
        )
        
        # 4. 特征重要性条形图
        save_path = os.path.join(save_dir, 'feature_importance.png') if save_dir else None
        figures['feature_importance'] = self.plot_top_features_bar(
            feature_importance, top_n=top_n,
            title=f'特征重要性条形图 (前{top_n}个最重要特征)',
            save_path=save_path
        )
        
        return figures


class VisualizationPipeline:
    """完整的可视化流水线"""
    
    def __init__(self, figsize=(12, 8), dpi=100):
        """
        初始化可视化流水线
        
        Args:
            figsize (tuple): 图像大小
            dpi (int): 图像分辨率
        """
        self.visualizer = Visualizer(figsize=figsize, dpi=dpi)
    
    def run(self, train_result, class_names=['恶性', '良性'], 
            top_n_features=5, save_dir=None):
        """
        执行完整的可视化流程
        
        Args:
            train_result (dict): 训练结果字典
            class_names (list): 类别名称
            top_n_features (int): 前N个特征
            save_dir (str, optional): 保存目录
        
        Returns:
            dict: 包含所有图像的字典
        """
        y_test = train_result['y_test']
        y_pred = train_result['y_pred']
        y_pred_proba = train_result['y_pred_proba']
        feature_importance = train_result['feature_importance']
        
        # 绘制所有图表
        figures = self.visualizer.plot_all(
            y_test, y_pred, y_pred_proba,
            feature_importance, class_names,
            top_n=top_n_features,
            save_dir=save_dir
        )
        
        return figures


if __name__ == "__main__":
    # 测试可视化模块
    from data_loader import DataLoader
    from preprocessing import PreprocessingPipeline
    from model_trainer import TrainingPipeline
    
    # 加载数据
    loader = DataLoader()
    X, y = loader.load_data()
    feature_names = loader.feature_names
    
    # 预处理
    prep_pipeline = PreprocessingPipeline(test_size=0.2, random_state=42)
    prep_result = prep_pipeline.run(X, y)
    
    # 模型训练
    train_pipeline = TrainingPipeline(random_state=42)
    train_result = train_pipeline.run(
        X_train=prep_result['X_train_scaled'],
        y_train=prep_result['y_train'],
        X_test=prep_result['X_test_scaled'],
        y_test=prep_result['y_test'],
        feature_names=feature_names
    )
    
    # 可视化
    viz_pipeline = VisualizationPipeline()
    figures = viz_pipeline.run(
        train_result,
        class_names=['恶性', '良性'],
        top_n_features=5,
        save_dir='./output'
    )
    
    print("\n可视化完成！")
