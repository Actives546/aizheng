"""
模型训练与网格搜索模块
用于实现逻辑回归模型，网格搜索L1和L2正则化的最佳C参数
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, make_scorer
)
import warnings
warnings.filterwarnings('ignore')


def recall_malignant(y_true, y_pred):
    """
    自定义评分函数：计算恶性肿瘤（标签0）的召回率
    用于网格搜索时优先选择漏诊最少的模型
    
    Args:
        y_true: 真实标签（0=恶性，1=良性）
        y_pred: 预测标签
    
    Returns:
        float: 恶性肿瘤的召回率
    """
    # 恶性肿瘤为正类（标签0）
    # 召回率 = TP / (TP + FN) = 正确识别的恶性 / 总恶性
    # 实际上：对于标签0，召回率 = recall_score(y_true, y_pred, pos_label=0)
    return recall_score(y_true, y_pred, pos_label=0)


# 创建可用于GridSearchCV的评分器
recall_malignant_scorer = make_scorer(recall_malignant, greater_is_better=True)


class ModelTrainer:
    """逻辑回归模型训练器"""
    
    def __init__(self, random_state=42):
        """
        初始化模型训练器
        
        Args:
            random_state (int): 随机种子
        """
        self.random_state = random_state
        self.best_model = None
        self.best_params = None
        self.best_score = None
        self.grid_search_results = None
        
        # 存储预测结果
        self.y_pred = None
        self.y_pred_proba = None
        self.y_test = None
    
    def get_default_param_grid(self):
        """
        获取默认的参数网格
        
        Returns:
            dict: 参数网格
        """
        return {
            'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear'],
            'max_iter': [1000]
        }
    
    def train_with_grid_search(self, X_train, y_train, 
                                 param_grid=None, cv=5, scoring='accuracy'):
        """
        使用网格搜索训练模型
        
        Args:
            X_train (np.ndarray): 训练集特征
            y_train (np.ndarray): 训练集标签
            param_grid (dict, optional): 参数网格，默认使用L1和L2的C参数搜索
            cv (int): 交叉验证折数
            scoring (str): 评分指标
        
        Returns:
            LogisticRegression: 最佳模型
        """
        if param_grid is None:
            param_grid = self.get_default_param_grid()
        
        print("=" * 60)
        print("模型训练 - 网格搜索")
        print("=" * 60)
        print(f"参数网格: {param_grid}")
        print(f"交叉验证折数: {cv}")
        print(f"评分指标: {scoring}")
        print("-" * 60)
        print("正在执行网格搜索...")
        
        # 创建基础模型
        base_model = LogisticRegression(random_state=self.random_state)
        
        # 创建网格搜索
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )
        
        # 执行搜索
        grid_search.fit(X_train, y_train)
        
        # 保存结果
        self.best_model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
        self.grid_search_results = grid_search.cv_results_
        
        print("-" * 60)
        print("✓ 网格搜索完成")
        print(f"最佳参数: {self.best_params}")
        print(f"最佳交叉验证得分: {self.best_score:.4f}")
        print("=" * 60)
        
        return self.best_model
    
    def print_grid_search_results(self, top_n=5):
        """
        打印网格搜索结果
        
        Args:
            top_n (int): 显示前N个最佳结果
        """
        if self.grid_search_results is None:
            raise ValueError("请先调用 train_with_grid_search() 执行网格搜索")
        
        print("\n" + "=" * 60)
        print(f"网格搜索结果 (Top {top_n})")
        print("=" * 60)
        
        # 获取排名和得分
        means = self.grid_search_results['mean_test_score']
        stds = self.grid_search_results['std_test_score']
        params = self.grid_search_results['params']
        
        # 按得分排序
        ranked_indices = np.argsort(means)[::-1]
        
        for i, idx in enumerate(ranked_indices[:top_n]):
            print(f"\n排名 {i+1}:")
            print(f"  参数: {params[idx]}")
            print(f"  平均得分: {means[idx]:.4f} (±{stds[idx]:.4f})")
        
        print("=" * 60)
    
    def predict(self, X_test):
        """
        使用最佳模型进行预测
        
        Args:
            X_test (np.ndarray): 测试集特征
        
        Returns:
            np.ndarray: 预测标签
        """
        if self.best_model is None:
            raise ValueError("请先调用 train_with_grid_search() 训练模型")
        
        self.y_pred = self.best_model.predict(X_test)
        self.y_pred_proba = self.best_model.predict_proba(X_test)[:, 1]
        
        return self.y_pred
    
    def evaluate(self, y_test, y_pred=None, y_pred_proba=None):
        """
        评估模型性能
        
        Args:
            y_test (np.ndarray): 真实标签
            y_pred (np.ndarray, optional): 预测标签
            y_pred_proba (np.ndarray, optional): 预测概率
        
        Returns:
            dict: 评估指标字典
        """
        if y_pred is None:
            if self.y_pred is None:
                raise ValueError("请先调用 predict() 进行预测，或提供 y_pred 参数")
            y_pred = self.y_pred
        
        if y_pred_proba is None:
            if self.y_pred_proba is None:
                raise ValueError("请先调用 predict() 进行预测，或提供 y_pred_proba 参数")
            y_pred_proba = self.y_pred_proba
        
        self.y_test = y_test
        
        # 计算各种评估指标
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'AUC-ROC': roc_auc_score(y_test, y_pred_proba),
            'AUC-PR': average_precision_score(y_test, y_pred_proba)
        }
        
        print("\n" + "=" * 60)
        print("模型性能评估")
        print("=" * 60)
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        print("=" * 60)
        
        return metrics
    
    def get_feature_importance(self, feature_names):
        """
        获取特征重要性（逻辑回归系数）
        
        Args:
            feature_names (list): 特征名称列表
        
        Returns:
            pd.DataFrame: 包含特征名称和系数的DataFrame
        """
        import pandas as pd
        
        if self.best_model is None:
            raise ValueError("请先调用 train_with_grid_search() 训练模型")
        
        # 获取系数
        coefficients = self.best_model.coef_[0]
        
        # 创建DataFrame
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients)
        })
        
        # 按绝对值排序
        feature_importance = feature_importance.sort_values(
            by='abs_coefficient', ascending=False
        )
        
        return feature_importance
    
    def get_top_features(self, feature_names, top_n=5):
        """
        获取影响最大的前N个特征
        
        Args:
            feature_names (list): 特征名称列表
            top_n (int): 前N个特征
        
        Returns:
            pd.DataFrame: 前N个特征的信息
        """
        feature_importance = self.get_feature_importance(feature_names)
        return feature_importance.head(top_n)
    
    def print_top_features(self, feature_names, top_n=5):
        """
        打印影响最大的前N个特征
        
        Args:
            feature_names (list): 特征名称列表
            top_n (int): 前N个特征
        """
        top_features = self.get_top_features(feature_names, top_n)
        
        print("\n" + "=" * 60)
        print(f"影响最大的前 {top_n} 个特征")
        print("=" * 60)
        print(f"{'排名':<4} {'特征名称':<25} {'系数':<12} {'方向':<10}")
        print("-" * 60)
        
        for i, (idx, row) in enumerate(top_features.iterrows(), 1):
            direction = "正相关 (+)" if row['coefficient'] > 0 else "负相关 (-)"
            print(f"{i:<4} {row['feature']:<25} {row['coefficient']:<12.4f} {direction:<10}")
        
        print("=" * 60)


class TrainingPipeline:
    """完整的模型训练流水线"""
    
    def __init__(self, random_state=42):
        """
        初始化训练流水线
        
        Args:
            random_state (int): 随机种子
        """
        self.trainer = ModelTrainer(random_state=random_state)
        self.metrics = None
    
    def run(self, X_train, y_train, X_test, y_test, feature_names, 
            param_grid=None, cv=5, scoring='accuracy', top_n_features=5):
        """
        执行完整的训练流程
        
        Args:
            X_train (np.ndarray): 训练集特征
            y_train (np.ndarray): 训练集标签
            X_test (np.ndarray): 测试集特征
            y_test (np.ndarray): 测试集标签
            feature_names (list): 特征名称列表
            param_grid (dict, optional): 参数网格
            cv (int): 交叉验证折数
            scoring (str): 评分指标
            top_n_features (int): 显示前N个重要特征
        
        Returns:
            dict: 包含所有训练结果的字典
        """
        # 1. 网格搜索训练
        self.trainer.train_with_grid_search(
            X_train, y_train, param_grid, cv, scoring
        )
        
        # 2. 打印网格搜索结果
        self.trainer.print_grid_search_results(top_n=5)
        
        # 3. 预测
        self.trainer.predict(X_test)
        
        # 4. 评估
        self.metrics = self.trainer.evaluate(y_test)
        
        # 5. 打印重要特征
        self.trainer.print_top_features(feature_names, top_n=top_n_features)
        
        # 6. 获取特征重要性
        feature_importance = self.trainer.get_feature_importance(feature_names)
        
        return {
            'best_model': self.trainer.best_model,
            'best_params': self.trainer.best_params,
            'best_score': self.trainer.best_score,
            'metrics': self.metrics,
            'y_pred': self.trainer.y_pred,
            'y_pred_proba': self.trainer.y_pred_proba,
            'y_test': y_test,
            'feature_importance': feature_importance
        }


if __name__ == "__main__":
    # 测试模型训练模块
    from data_loader import DataLoader
    from preprocessing import PreprocessingPipeline
    
    # 加载数据
    loader = DataLoader()
    X, y = loader.load_data()
    feature_names = loader.feature_names
    
    # 预处理
    pipeline = PreprocessingPipeline(test_size=0.2, random_state=42)
    prep_result = pipeline.run(X, y)
    
    # 模型训练
    trainer_pipeline = TrainingPipeline(random_state=42)
    train_result = trainer_pipeline.run(
        X_train=prep_result['X_train_scaled'],
        y_train=prep_result['y_train'],
        X_test=prep_result['X_test_scaled'],
        y_test=prep_result['y_test'],
        feature_names=feature_names
    )
    
    print("\n训练完成！")
    print(f"最佳模型参数: {train_result['best_params']}")
    print(f"测试集准确率: {train_result['metrics']['Accuracy']:.4f}")
