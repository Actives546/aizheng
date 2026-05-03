"""
特征工程与标准化模块
用于实现特征标准化和数据集划分
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:
    """数据预处理类"""
    
    def __init__(self, test_size=0.2, random_state=42):
        """
        初始化预处理器
        
        Args:
            test_size (float): 测试集比例，默认0.2
            random_state (int): 随机种子，确保可重复性
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # 存储划分后的数据
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        # 存储标准化后的数据
        self.X_train_scaled = None
        self.X_test_scaled = None
    
    def split_data(self, X, y):
        """
        划分数据集为训练集和测试集
        
        Args:
            X (np.ndarray): 特征矩阵
            y (np.ndarray): 标签向量
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print("=" * 60)
        print("数据集划分")
        print("=" * 60)
        print(f"原始数据规模: {X.shape}")
        print(f"测试集比例: {self.test_size}")
        print(f"随机种子: {self.random_state}")
        
        # 划分数据集（使用stratify保持类别比例）
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        print(f"训练集规模: {self.X_train.shape}")
        print(f"测试集规模: {self.X_test.shape}")
        print("=" * 60)
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def fit_scaler(self, X_train=None):
        """
        拟合标准化器（仅在训练集上）
        
        Args:
            X_train (np.ndarray, optional): 训练集特征，默认使用已划分的数据
        """
        if X_train is None:
            if self.X_train is None:
                raise ValueError("请先调用 split_data() 划分数据集，或提供 X_train 参数")
            X_train = self.X_train
        
        print("\n" + "=" * 60)
        print("特征标准化")
        print("=" * 60)
        print("正在拟合 StandardScaler...")
        
        self.scaler.fit(X_train)
        self.is_fitted = True
        
        print("✓ StandardScaler 拟合完成")
        print(f"特征均值范围: [{self.scaler.mean_.min():.4f}, {self.scaler.mean_.max():.4f}]")
        print(f"特征标准差范围: [{self.scaler.scale_.min():.4f}, {self.scaler.scale_.max():.4f}]")
        print("=" * 60)
    
    def transform(self, X):
        """
        使用已拟合的标准化器转换数据
        
        Args:
            X (np.ndarray): 待转换的特征矩阵
        
        Returns:
            np.ndarray: 标准化后的特征矩阵
        """
        if not self.is_fitted:
            raise ValueError("请先调用 fit_scaler() 拟合标准化器")
        
        return self.scaler.transform(X)
    
    def fit_transform(self, X_train=None, X_test=None):
        """
        拟合标准化器并转换训练集和测试集
        
        Args:
            X_train (np.ndarray, optional): 训练集特征
            X_test (np.ndarray, optional): 测试集特征
        
        Returns:
            tuple: (X_train_scaled, X_test_scaled)
        """
        if X_train is None:
            if self.X_train is None:
                raise ValueError("请先调用 split_data() 划分数据集，或提供 X_train 参数")
            X_train = self.X_train
            X_test = self.X_test
        
        # 拟合标准化器
        self.fit_scaler(X_train)
        
        # 转换数据
        self.X_train_scaled = self.transform(X_train)
        if X_test is not None:
            self.X_test_scaled = self.transform(X_test)
        
        print("\n标准化完成:")
        print(f"训练集标准化后均值: {self.X_train_scaled.mean():.6f}")
        print(f"训练集标准化后标准差: {self.X_train_scaled.std():.6f}")
        if self.X_test_scaled is not None:
            print(f"测试集标准化后均值: {self.X_test_scaled.mean():.6f}")
            print(f"测试集标准化后标准差: {self.X_test_scaled.std():.6f}")
        print("=" * 60)
        
        return self.X_train_scaled, self.X_test_scaled
    
    def get_scaled_data(self):
        """
        获取标准化后的数据
        
        Returns:
            tuple: (X_train_scaled, X_test_scaled, y_train, y_test)
        """
        if self.X_train_scaled is None:
            raise ValueError("请先调用 fit_transform() 进行标准化")
        
        return (self.X_train_scaled, self.X_test_scaled, 
                self.y_train, self.y_test)
    
    def get_scaler(self):
        """
        获取标准化器对象
        
        Returns:
            StandardScaler: 已拟合的标准化器
        """
        if not self.is_fitted:
            raise ValueError("请先调用 fit_scaler() 拟合标准化器")
        
        return self.scaler
    
    def inverse_transform(self, X_scaled):
        """
        逆标准化操作
        
        Args:
            X_scaled (np.ndarray): 标准化后的数据
        
        Returns:
            np.ndarray: 原始尺度的数据
        """
        if not self.is_fitted:
            raise ValueError("请先调用 fit_scaler() 拟合标准化器")
        
        return self.scaler.inverse_transform(X_scaled)
    
    def print_data_distribution(self):
        """打印训练集和测试集的类别分布"""
        if self.y_train is None or self.y_test is None:
            raise ValueError("请先调用 split_data() 划分数据集")
        
        print("\n" + "=" * 60)
        print("类别分布")
        print("=" * 60)
        
        # 训练集分布
        train_benign = np.sum(self.y_train == 1)
        train_malignant = np.sum(self.y_train == 0)
        train_total = len(self.y_train)
        
        print(f"训练集类别分布:")
        print(f"  良性 (Benign): {train_benign} ({train_benign/train_total*100:.2f}%)")
        print(f"  恶性 (Malignant): {train_malignant} ({train_malignant/train_total*100:.2f}%)")
        
        # 测试集分布
        test_benign = np.sum(self.y_test == 1)
        test_malignant = np.sum(self.y_test == 0)
        test_total = len(self.y_test)
        
        print(f"\n测试集类别分布:")
        print(f"  良性 (Benign): {test_benign} ({test_benign/test_total*100:.2f}%)")
        print(f"  恶性 (Malignant): {test_malignant} ({test_malignant/test_total*100:.2f}%)")
        print("=" * 60)


class PreprocessingPipeline:
    """完整的预处理流水线"""
    
    def __init__(self, test_size=0.2, random_state=42):
        """
        初始化预处理流水线
        
        Args:
            test_size (float): 测试集比例
            random_state (int): 随机种子
        """
        self.preprocessor = DataPreprocessor(test_size, random_state)
    
    def run(self, X, y):
        """
        执行完整的预处理流程
        
        Args:
            X (np.ndarray): 特征矩阵
            y (np.ndarray): 标签向量
        
        Returns:
            dict: 包含所有预处理结果的字典
        """
        # 1. 划分数据集
        self.preprocessor.split_data(X, y)
        
        # 2. 打印类别分布
        self.preprocessor.print_data_distribution()
        
        # 3. 标准化特征
        X_train_scaled, X_test_scaled = self.preprocessor.fit_transform()
        
        # 4. 获取最终数据
        X_train_scaled, X_test_scaled, y_train, y_test = self.preprocessor.get_scaled_data()
        
        return {
            'X_train': self.preprocessor.X_train,
            'X_test': self.preprocessor.X_test,
            'y_train': y_train,
            'y_test': y_test,
            'X_train_scaled': X_train_scaled,
            'X_test_scaled': X_test_scaled,
            'scaler': self.preprocessor.get_scaler()
        }


if __name__ == "__main__":
    # 测试预处理模块
    from data_loader import DataLoader
    
    # 加载数据
    loader = DataLoader()
    X, y = loader.load_data()
    
    # 使用预处理流水线
    pipeline = PreprocessingPipeline(test_size=0.2, random_state=42)
    result = pipeline.run(X, y)
    
    print("\n预处理完成！")
    print(f"标准化后训练集形状: {result['X_train_scaled'].shape}")
    print(f"标准化后测试集形状: {result['X_test_scaled'].shape}")
