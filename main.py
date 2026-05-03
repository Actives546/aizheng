"""
乳腺癌良恶性分类模型主程序
整合所有模块，执行完整的模型训练和可视化流程
"""

import os
import warnings
warnings.filterwarnings('ignore')

from data_loader import DataLoader
from preprocessing import PreprocessingPipeline
from model_trainer import TrainingPipeline, recall_malignant_scorer
from visualizer import VisualizationPipeline


class BreastCancerClassifier:
    """乳腺癌良恶性分类完整流程"""
    
    def __init__(self, 
                 test_size=0.2, 
                 random_state=42,
                 cv_folds=5,
                 scoring_metric='recall_malignant',
                 top_n_features=5):
        """
        初始化分类器
        
        Args:
            test_size (float): 测试集比例
            random_state (int): 随机种子
            cv_folds (int): 交叉验证折数
            scoring_metric (str): 网格搜索评分指标
                - 'recall_malignant': 恶性肿瘤召回率（优先选择漏诊最少的模型，推荐）
                - 'accuracy': 准确率
                - 'recall': 良性召回率
                - 'precision': 精确率
                - 'f1': F1分数
            top_n_features (int): 显示前N个重要特征
        """
        self.test_size = test_size
        self.random_state = random_state
        self.cv_folds = cv_folds
        self.scoring_metric = scoring_metric
        self.top_n_features = top_n_features
        
        # 存储结果
        self.data_loader = None
        self.preprocessing_result = None
        self.training_result = None
        self.figures = None
    
    def print_header(self):
        """打印程序头部"""
        print("\n" + "=" * 70)
        print("     乳腺癌良恶性自动诊断系统 - 基于逻辑回归模型")
        print("     Breast Cancer Malignancy/Benign Classification System")
        print("=" * 70)
        print(f"  数据集: 威斯康星乳腺癌数据集 (Wisconsin Breast Cancer Dataset)")
        print(f"  模型: 逻辑回归 (Logistic Regression)")
        print(f"  正则化: L1 和 L2 网格搜索")
        print(f"  随机种子: {self.random_state}")
        print("=" * 70 + "\n")
    
    def load_data(self):
        """加载数据"""
        print("-" * 70)
        print("【步骤 1/4】数据加载")
        print("-" * 70)
        
        self.data_loader = DataLoader()
        X, y = self.data_loader.load_data()
        
        # 打印数据摘要
        self.data_loader.print_data_summary()
        
        return X, y
    
    def preprocess_data(self, X, y):
        """数据预处理"""
        print("\n" + "-" * 70)
        print("【步骤 2/4】数据预处理")
        print("-" * 70)
        
        pipeline = PreprocessingPipeline(
            test_size=self.test_size,
            random_state=self.random_state
        )
        
        self.preprocessing_result = pipeline.run(X, y)
        
        return self.preprocessing_result
    
    def train_model(self, prep_result):
        """模型训练"""
        print("\n" + "-" * 70)
        print("【步骤 3/4】模型训练与网格搜索")
        print("-" * 70)
        
        # 定义参数网格
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear'],
            'max_iter': [1000]
        }
        
        print(f"参数网格: {param_grid}")
        print(f"交叉验证折数: {self.cv_folds}")
        
        # 确定实际使用的评分指标
        if self.scoring_metric == 'recall_malignant':
            actual_scoring = recall_malignant_scorer
            print(f"评分指标: 恶性肿瘤召回率 (recall_malignant) - 优先选择漏诊最少的模型")
        else:
            actual_scoring = self.scoring_metric
            print(f"评分指标: {self.scoring_metric}")
        
        pipeline = TrainingPipeline(random_state=self.random_state)
        
        self.training_result = pipeline.run(
            X_train=prep_result['X_train_scaled'],
            y_train=prep_result['y_train'],
            X_test=prep_result['X_test_scaled'],
            y_test=prep_result['y_test'],
            feature_names=self.data_loader.feature_names,
            param_grid=param_grid,
            cv=self.cv_folds,
            scoring=actual_scoring,
            top_n_features=self.top_n_features
        )
        
        return self.training_result
    
    def visualize_results(self, train_result, save_dir='./output'):
        """可视化结果"""
        print("\n" + "-" * 70)
        print("【步骤 4/4】结果可视化")
        print("-" * 70)
        
        # 确保输出目录存在
        os.makedirs(save_dir, exist_ok=True)
        print(f"图像将保存至: {os.path.abspath(save_dir)}")
        
        pipeline = VisualizationPipeline(figsize=(12, 8), dpi=100)
        
        self.figures = pipeline.run(
            train_result,
            class_names=['恶性', '良性'],
            top_n_features=self.top_n_features,
            save_dir=save_dir
        )
        
        return self.figures
    
    def print_summary(self):
        """打印最终摘要"""
        print("\n" + "=" * 70)
        print("     最终结果摘要")
        print("=" * 70)
        
        if self.training_result:
            metrics = self.training_result['metrics']
            best_params = self.training_result['best_params']
            
            print("\n【最佳模型参数】")
            print(f"  正则化参数 C: {best_params['C']}")
            print(f"  正则化类型: {best_params['penalty'].upper()}")
            
            print("\n【模型性能指标】")
            print(f"  准确率 (Accuracy):     {metrics['Accuracy']:.4f} ({metrics['Accuracy']*100:.2f}%)")
            print(f"  精确率 (Precision):    {metrics['Precision']:.4f} ({metrics['Precision']*100:.2f}%)")
            print(f"  召回率 (Recall):       {metrics['Recall']:.4f} ({metrics['Recall']*100:.2f}%)")
            print(f"  F1分数 (F1-Score):     {metrics['F1-Score']:.4f} ({metrics['F1-Score']*100:.2f}%)")
            print(f"  AUC-ROC:                {metrics['AUC-ROC']:.4f}")
            print(f"  AUC-PR:                 {metrics['AUC-PR']:.4f}")
            
            print("\n【医学意义解释】")
            print("  - 准确率: 总体预测正确的比例")
            print("  - 精确率: 预测为良性中实际为良性的比例")
            print("  - 召回率: 实际为良性中被正确预测的比例")
            print("  - 对于癌症诊断，需要特别关注:")
            print("    • 假阴性 (FN): 恶性被误诊为良性 - 最危险！")
            print("    • 假阳性 (FP): 良性被误诊为恶性 - 会导致不必要的治疗")
            print("  - AUC-ROC 越高，模型区分良恶性的能力越强")
            
            print("\n【正则化说明】")
            print(f"  - 选择了 {best_params['penalty'].upper()} 正则化")
            print(f"  - C = {best_params['C']} (C越小，正则化越强)")
            if best_params['penalty'] == 'l1':
                print("  - L1正则化: 可以产生稀疏解，进行特征选择")
            else:
                print("  - L2正则化: 倾向于让所有特征都有小的系数")
        
        print("\n" + "=" * 70)
        print("     程序执行完成！")
        print("=" * 70)
    
    def run(self, save_dir='./output'):
        """
        执行完整流程
        
        Args:
            save_dir (str): 可视化结果保存目录
        
        Returns:
            dict: 包含所有结果的字典
        """
        # 打印头部
        self.print_header()
        
        # 步骤1: 加载数据
        X, y = self.load_data()
        
        # 步骤2: 数据预处理
        prep_result = self.preprocess_data(X, y)
        
        # 步骤3: 模型训练
        train_result = self.train_model(prep_result)
        
        # 步骤4: 可视化
        self.visualize_results(train_result, save_dir=save_dir)
        
        # 打印摘要
        self.print_summary()
        
        return {
            'data_loader': self.data_loader,
            'preprocessing_result': self.preprocessing_result,
            'training_result': self.training_result,
            'figures': self.figures
        }


def main():
    """主函数"""
    # 创建分类器实例
    classifier = BreastCancerClassifier(
        test_size=0.2,
        random_state=42,
        cv_folds=5,
        scoring_metric='accuracy',
        top_n_features=5
    )
    
    # 运行完整流程
    results = classifier.run(save_dir='./output')
    
    return results


if __name__ == "__main__":
    results = main()
