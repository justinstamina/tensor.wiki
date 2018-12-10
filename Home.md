
# 机器学习基础（1）线性回归

## 1. 概述

线性回归试图学习一个通过属性（特征）的线性组合来进行预测的函数，首先做以下符号约定：  
- $\boldsymbol{x}=[x_1,x_2,...,x_d]\in{\mathbb{R}^{d\times{1}}}$：单个样本, 共有 $d$ 维特征。第 $i$ 个样本记作 $\boldsymbol{x_i}$。
- $x_{i, j}$：对第 $i$ 个样本 $\boldsymbol{x_i}$ 的第 $j$ 个元素。

**注意，一个样本通常记作向量形式，用粗体字母表示。元素通常是标量，用细体表示。**

那么，以单个样本 $\boldsymbol{x}$ 为例, 线性模型可以形式化的表示如下

\begin{equation}
f(\boldsymbol{x})=w_1{x_1}+w_2{x_2}+\cdots+w_d{x_d}+b
\end{equation}
 
其中 $w_i$ 表示权重，代表 $\boldsymbol{x}$ 各个元素（即第$i$个特征 $x_i$）对函数的输出值（即模型的预测值） $f(\boldsymbol{x})$ 的影响的大小; $b$ 是偏置（bias），也叫截距。上式可以写作向量形式：

\begin{equation}
f(\boldsymbol{x})=\boldsymbol{W}^T\boldsymbol{x}+b
\end{equation}

其中， $\boldsymbol{W}=[w_1,w_2,...,w_d]\in{\mathbb{R}^{d\times{1}}}$。

## 2. 线性回归

### 2.1 基本形式

机器学习中，很多高级分类和回归方法都是在最基本的线性模型上改进得来的。这里简要介绍下机器学习中基本的线性模型。

给定数据集 $D=\{(\boldsymbol{x_1},y_1),(\boldsymbol{x_2},y_2),...,(\boldsymbol{x_m},y_m)\}$, 这里 $(\boldsymbol{x_i},y_i)$ 是一对样本， 我们希望训练一个线性模型，给定输入$\boldsymbol{x_i}$, 得到的预测值尽可能接近真实的标签 $y_i$。形式化的表示如下：

\begin{equation}
f(\boldsymbol{x_i})=\boldsymbol{W}^T\boldsymbol{x_i}+b，使得:{f(\boldsymbol{x_i})\approx{y_i}}
\end{equation}

接下来的关键就是确定权重 $\boldsymbol{W}$ 和 $b$，即可得到从给定输入映射到相应输出的线性模型。

### 2.2 参数求解

#### 2.2.1 损失函数（目标函数）

对于线性回归而言，标签$y$一般是连续的值，因此为了衡量模型的输出与标签之间有多大的差异，常常使用均方误差（MSE，mean squared error）, 或者平均绝对误差（MAE，mean absolute error）。 均方误差就是计算训练样本上模型输出和真实标签之间的差的平方和的均值，平均绝对误差就是计算训练样本上模型输出和真实标签差的绝对值的均值，为了方便记 $\hat{y_i}=f(\boldsymbol{x_i})$, 假设 $D$ 中 $m$ 个样本都用作训练，那么两种损失可以表示如下：

\begin{equation}
MSE=\frac{1}{m}\sum_{i=1}^{m}{(\hat{y_i}-y_i)^2}
\end{equation}

\begin{equation}
MAE=\frac{1}{m}\sum_{i=1}^{m}{\left|\hat{y_i}-y_i\right|}
\end{equation}

本文使用最常用的MSE来介绍接下来的内容。  
如果将模型在训练样本上的预测值和对应的真实值都列为向量形式，例如, $\boldsymbol{Y}=[y_1,y_2,...,y_m]\in{\mathbb{R}^{m\times{1}}}$， $\boldsymbol{\hat{Y}}=[\hat{y_1},\hat{y_2},...,\hat{y_m}]\in{\mathbb{R}^{m\times{1}}}$。那么，MSE损失可以向量化表示为：

\begin{equation}
MSE=\frac{1}{m}\lVert{\boldsymbol{Y}-\boldsymbol{\hat{Y}}}\rVert_2^2
\end{equation}

上式实际是预测值和真实值之间的欧式距离，这个损失函数也叫做平方损失。定义好损失函数之后，就可以进行参数($\boldsymbol{W}$和$b$)的求解了。

这里介绍两种参数求解的方式，第一种是最小二乘法，可以得到解析解；第二种是梯度下降法，对于线性回归一般可以得到最优解。

#### 2.2.2 参数求解方法一：最小二乘法

当使用均方损失函数作为目标函数的时候，线性回归（确切的说是无约束的线性回归，即对权重$\boldsymbol{W}$和偏置$b$无约束条件）的参数可以使用著名的最小二乘方法得到。这里简单介绍下最小二乘方法的推导过程。

如前所述，我们希望找到使我们的目标函数最小化的参数（权重$\boldsymbol{W}$和偏置$b$），即，

\begin{equation}
\boldsymbol{W},b=arg\min_{(\boldsymbol{W},b)}{(\sum_{i=1}^{m}{(\hat{y_i}-y_i)^2})}
\end{equation}

将（3）带入（7），得到：

\begin{equation}
\boldsymbol{W},b=arg\min_{(\boldsymbol{W},b)}{(\sum_{i=1}^{m}{(\boldsymbol{W}^T\boldsymbol{x_i}+b-y_i)^2})}
\end{equation}

要想最小化上式，由于目标函数是关于参数的凸函数（可以证明，二阶导非负），因此我们可以得到解析解。即当它对参数的导数为0时，得到的参数 $\boldsymbol{W}$ 和 $b$ 就是最优的参数。为了方便表示，使用 $L(\boldsymbol{W},b)$ 代表上面的平方损失函数，则 $L$ 对参数的导数即为：

\begin{equation}
\frac{\partial{L(\boldsymbol{W},b)}}{\partial{\boldsymbol{W}}}
=2\sum_{i=1}^{m}{[\boldsymbol{x_i}(\boldsymbol{W}^T\boldsymbol{x_i}+b-y_i)]}
\end{equation}

\begin{equation}
\frac{\partial{L(\boldsymbol{W},b)}}{\partial{b}}
=2\sum_{i=1}^{m}{(\boldsymbol{W}^T\boldsymbol{x_i}+b-y_i)}
\end{equation}

注意，上式中 $\boldsymbol{W}^T\boldsymbol{x_i}$ 是个标量，$\boldsymbol{W}^T$ 和 $\boldsymbol{x_i}$ 分别是行向量和列向量。  
令上面两个导数为零，我们可以得到最佳的参数如下：

\begin{equation}
\boldsymbol{W}=
\left[ \sum_{i=1}^{m}
{(\boldsymbol{x_i}-\boldsymbol{\overline{x}})\cdot\boldsymbol{x_i}^T}
\right]^{-1}
\left[\sum_{i=1}^{m}
{(\boldsymbol{x_i}-\boldsymbol{\overline{x}})\cdot{y_i}}
\right]
\end{equation}

\begin{equation}
b=\frac{1}{m}\sum_{i=1}^{m}{(y_i-\boldsymbol{W}^T\boldsymbol{x_i})}
\end{equation}

其中 $\boldsymbol{\overline{x}}$ 是 $\boldsymbol{x}$ 的均值向量，即 $\boldsymbol{\overline{x}}=\frac{1}{m}{\sum_{i=1}^{m}{\boldsymbol{x_i}}}$。至此，我们已经推出了最小二乘法的解，使用这两个式子可以利用训练样本来得到最优的参数。

值得注意的是，上式中出现了 $\boldsymbol{x}$ 的均值向量 $\boldsymbol{\overline{x}}$， 如果我们对数据进行预处理的时候进行了中心化操作（即每个输入 $\boldsymbol{x}$ 减去所有样本的均值向量，使得整体的输入空间的样本分布以原点为质心），那么 $\boldsymbol{\overline{x}}=\boldsymbol{0}$，上式可以大大简化：

\begin{equation}
\boldsymbol{W}=
\left(\sum_{i=1}^{m}
{\boldsymbol{x_i}\cdot\boldsymbol{x_i}^T}
\right)^{-1}
\left(\sum_{i=1}^{m}
{\boldsymbol{x_i}\cdot{y_i}}
\right)=(\boldsymbol{X}^T\boldsymbol{X})^{-1}\boldsymbol{X}^T\boldsymbol{Y}
\end{equation}

\begin{equation}
b=\frac{1}{m}\sum_{i=1}^{m}{y_i}
\end{equation}

这里 $\boldsymbol{X}=[\boldsymbol{x_1},\boldsymbol{x_2},...,\boldsymbol{x_m}]^T\in{\mathbb{R}^{m\times{d}}}$，即将样本按照一行一样本，一列一特征的形式排成矩阵。

实际使用中，即使不做中心化，也可以写成上式的矩阵形式。只需要在 $\boldsymbol{X}$ 末尾添加一列全为1的列（添加到特征轴上），变成 $m*(d+1)$ 的矩阵，然后就可以直接使用（13）得到权重和偏置，这时候的偏置对应 $\boldsymbol{W}$ 中的最后一个元素（全为1的列添加到 $\boldsymbol{X}$ 的第 $k$ 列，那么 $\boldsymbol{W}$ 的对应第 $k$ 个元素就是原先的偏置b）。事实上，（13）恰恰是在众多的机器学习资料中著名的**正规方程**（一般采用本段叙述的方式计算，即将 $b$ 隐式的包含进 $\boldsymbol{W}$ 中），并且这一种矩阵形式的计算方式采用的更加普遍，因为这可以方便的实现向量化计算而不需要使用显式的 for 循环，计算效率更高。

#### 2.2.3 参数求解方法二：梯度下降法

对于多数的优化问题，都可以使用梯度下降法来进行优化，从而得到最优（或次优）的参数。

梯度下降法包含3个步骤：  
1) 随机初始化参数，这里是权重 $\boldsymbol{W}$ 和偏置 $b$。  
2) 计算损失函数相对参数的梯度，即（9）和（10）, 记两个梯度分别为 d$W$ , d$b$  
3) 给定合适的学习率 $\alpha>0$, 更新参数：

\begin{equation}
\begin{cases}
W=W-\alpha\cdot{\frac{\partial{L}}{\partial{\boldsymbol{W}}}}\\
d=d-\alpha\cdot{\frac{\partial{L}}{\partial{\boldsymbol{b}}}}
\end{cases}
\end{equation}

重复2-3步若干次，直到收敛或者损失函数几乎不再变化，即可得到最优参数（或者次最优）。

梯度下降法数学上的解释是，我们期望最小化损失函数，就是希望找到损失函数的极小值，对于连续光滑函数，极值点位于梯度为0处，所以我们应该去寻找损失函数相对参数梯度为0的点。那么，假设我们的初始参数没有使得梯度为零，我们该怎么调节参数呢？

以最简单的二次函数为例：

![181211.png](attachment:image.png)

现在假设我们的参数在c点，可以得出出梯度为正，这意味着W变大一点将会使损失函数增大，所以在这种情形下我们应该减小W。再假设现在的参数点在b，那么梯度为负，这意味着我们增大W一点将会使损失函数剑侠，所以在这种情况下应该增大W。总结起来就是，**为了最小化目标函数，参数的调节应该向梯度的反方向前进**，这就是梯度下降法最朴素的解释。对应到（15），当梯度为正，会减小参数；梯度为负，会增大参数；设置合适的学习率的情况下，对于线性回归将可以非常接近最优解。

这里已经介绍了两种求解线性回归参数的方法：最小二乘法和梯度下降法。最小二乘法可以直接计算得出解析解，是最优的；而梯度下降法可以无限逼近最优解。两种方法的特点总结如下：    

最小二乘法：
- 直接计算解析解，最优；
- 在特征维数很高的时候，正规方程中矩阵维数过高，计算负担和存储负担加重，甚至不可计算。  

梯度下降法：  
- 逼近最优解，参数设置不合理，精度可能不是特别高。
- 适合各种情况，对于高维数据可以很快计算参数。

## 总结

本文介绍了机器学习中基石性的算法——线性回归。它蕴含着最朴素的机器学习思想。  
线性回归非常简单，并且参数求解也很容易，本文着重推导了线性回归使用平方损失时的参数求解方法：即最小二乘方法和梯度下降法。最小二乘法的推导使用损失函数对参数的梯度计算，梯度为零时对于的参数就是解析解。最小二乘方法则不断地对初始参数做微小的增减，来不断最小化损失函数。两种方式都可以估计线性回归的参数。梯度下降法更加常用，并且是多数优化问题的首选方法。
