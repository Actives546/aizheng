"""
数据加载与预处理模块
用于加载威斯康星乳腺癌数据集，进行数据探索和初步处理
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer


class DataLoader:
    """威斯康星乳腺癌数据集加载器"""
    
    def __init__(self):
        """初始化数据加载器"""
        self.data = None
        self.feature_names = None
        self.target_names = None
        self.df = None
    
    def load_data(self):
        """
        加载威斯康星乳腺癌数据集
        
        Returns:
            tuple: (X, y) 特征矩阵和标签向量
        """
        # 加载内置数据集
        breast_cancer = load_breast_cancer()
        
        self.data = breast_cancer
        self.X = breast_cancer.data
        self.y = breast_cancer.target
        self.feature_names = breast_cancer.feature_names
        self.target_names = breast_cancer.target_names
        
        # 创建DataFrame方便数据探索
        self.df = pd.DataFrame(self.X, columns=self.feature_names)
        self.df['target'] = self.y
        
        return self.X, self.y
    
    def get_data_info(self):
        """
        获取数据集基本信息
        
        Returns:
            dict: 包含数据集信息的字典
        """
        if self.df is None:
            raise ValueError("请先调用 load_data() 加载数据")
        
        info = {
            '样本数量': self.X.shape[0],
            '特征数量': self.X.shape[1],
            '特征名称': list(self.feature_names),
            '类别数量': len(np.unique(self.y)),
            '类别名称': list(self.target_names),
            '良性样本数': int(np.sum(self.y == 1)),
            '恶性样本数': int(np.sum(self.y == 0)),
            '良性比例': f"{np.sum(self.y == 1) / len(self.y) * 100:.2f}%",
            '恶性比例': f"{np.sum(self.y == 0) / len(self.y) * 100:.2f}%"
        }
        
        return info
    
    def get_missing_values_info(self):
        """
        检查缺失值情况
        
        Returns:
            pd.Series: 每列的缺失值数量
        """
        if self.df is None:
            raise ValueError("请先调用 load_data() 加载数据")
        
        return self.df.isnull().sum()
    
    def get_basic_statistics(self):
        """
        获取数据的基本统计信息
        
        Returns:
            pd.DataFrame: 描述性统计信息
        """
        if self.df is None:
            raise ValueError("请先调用 load_data() 加载数据")
        
        return self.df.describe()
    
    def get_feature_data(self):
        """
        获取特征数据（不包含目标列）
        
        Returns:
            pd.DataFrame: 特征数据
        """
        if self.df is None:
            raise ValueError("请先调用 load_data() 加载数据")
        
        return self.df.drop('target', axis=1)
    
    def get_target_data(self):
        """
        获取目标标签
        
        Returns:
            pd.Series: 目标标签
        """
        if self.df is None:
            raise ValueError("请先调用 load_data() 加载数据")
        
        return self.df['target']
    
    def print_data_summary(self):
        """打印数据摘要信息"""
        info = self.get_data_info()
        
        print("=" * 60)
        print("威斯康星乳腺癌数据集摘要")
        print("=" * 60)
        print(f"样本数量: {info['样本数量']}")
        print(f"特征数量: {info['特征数量']}")
        print(f"类别数量: {info['类别数量']}")
        print(f"类别名称: {info['类别名称']}")
        print("-" * 60)
        print(f"良性样本数: {info['良性样本数']} ({info['良性比例']})")
        print(f"恶性样本数: {info['恶性样本数']} ({info['恶性比例']})")
        print("-" * 60)
        print(f"前10个特征名称: {info['特征名称'][:10]}")
        print("=" * 60)
        
        # 检查缺失值
        missing = self.get_missing_values_info()
        total_missing = missing.sum()
        print(f"\n缺失值总数: {total_missing}")
        if total_missing == 0:
            print("✓ 数据集中无缺失值")
        else:
            print("⚠ 存在缺失值:")
            print(missing[missing > 0])


if __name__ == "__main__":
    # 测试数据加载器
    loader = DataLoader()
    X, y = loader.load_data()
    
    print("数据加载测试:")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    
    loader.print_data_summary()
