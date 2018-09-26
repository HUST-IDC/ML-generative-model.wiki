# Generative Models 大纲

学习deep generative model以及在NLP中的应用，其中generative model学习曲线更陡一些，在掌握了bayesian inference的基本原理之后，就比较容易理解最新的deep generative model了。

从理解topic model这个最典型的generative model在nlp中的应用作为出发点，方便大家将来阅读理解论文。

## 概率

### 基本概率知识

#### 学习材料
- Blei's lecture notes: A quick review of probability
http://www.cs.columbia.edu/~blei/fogm/2018F/materials/probability-review.pdf
或者
- PRML 1.2 （1.2.1, 1.2.2)

optional reading
- http://cs229.stanford.edu/section/cs229-prob.pdf
 http://cs229.stanford.edu/section/cs229-prob-slide.pdf

#### 学习要点

- 多元随机变量的概率
**joint distribution**：Graphical model就是对联合概率分布做简化后的表现形式。
**marginal distribution**: 对某几维度上变量做了积分或者求和的结果，消除掉某几维度上变量。
**conditional distribution**：观测数据之后得到更新的概率分布。
**independence** and **conditional independence**

- **Bayes公式**和**条件概率**的各种形式需要非常熟练。
$$
p(C|W) = \frac{p(CW)}{p(W)}=\frac{p(CW)}{\int P(CW) d C} = \frac{p(W|C)p(C)}{\int p(W|C)p(C) d C} 
$$

p(W) 的值与C的取值无关，所以
$$
p(C|W) \propto p(CW) = p(W|C)p(C)
$$
上面这个对Bayes公式和条件概率应用就是我们日常用的Naive Bayes (NB)分类的方法。但这里的NB分类只是使用了Bayes公式，而不是使用了bayesian inference 。

- 概率**chain rule**
非常很重要，在graphical model和language model里都有用到，都是利用Markov chain对原始的chain rule给出的计算表达式做简化。（还有另外一个chain rule，是多元微积分里求导的chain rule就是神经网络计算图做优化的核心算法backpropogation，其实非常简单。大家可以回头看看。）

### **Bayesian**方法基本框架

#### 学习材料

- PRML 1.2.3
- GIBBS SAMPLING FOR THE UNINITIATED  其中的**1.1 Why integrals?**
http://users.umiacs.umd.edu/~resnik/pubs/LAMP-TR-153.pdf

#### 学习要点
 
- 大家在大学的概率统计中通常都是频率学派(Frequentist)的方法，很少讲述Bayesian学派的方法。Bayes公式本身是可以用于Frequentist方法也可以Bayesian方法的。

- Bayesian inference的核心问题就是**根据观测值求解变量（参数）的后验概率分布**。Bayesian方法中inference和learning是在统一框架下等价的。

$$
p(\theta|X) = \frac{p(X|\theta)p(\theta)}{p(X)} = \frac{p(X|\theta)p(\theta)}{\int p(X|\theta)p(\theta) d \theta}
$$
上面参数为$\theta$, 
观测到（已知）的变量为X，也称为evidence或者data。
$p(\theta)$是参数$\theta$先验概率prior。
 $p(X|\theta)$是likelihood。
 $p(\theta|X)$是参数$\theta$后验概率posterior。

- Bayesian方法中只有hyperparameter是固定的，所有参数都是随机变量。也就是说参数不是一个未知但有着某个固定值的量，参数的取值是不确定的，其取值遵循某个概率分布。为了加深理解请参考后面文本处理相关的常用概率分布的实际例子。
 
- 理解为何对于处理字，词，句，文章等离散变量的自然语言问题，要做积分运算。高维变量（参数）$\theta$的积分问题是导致Bayesian inference变得intractable的根源，也是为何在实际问题中我们不得不采用的各种近似推理方法的原因。


### MLE，MAP和Bayesian inference

#### 学习材料
- Parameter estimation for text analysis 中的 **2 Parameter estimation approaches**
http://www.arbylon.net/publications/text-est2.pdf
- PRML 1.2.5, 1.2.6

#### 学习要点
首先根据文本处理的例子，理解什么是**MLE/MAP**，彼此的区别在哪里，然后在此基础上理解完整的Bayesian inference。
此外 PRML 1.2.5中regression的例子其实也是说明MLE/MAP的一个典型的例子。
如果从概率的角度，将每个数据点$(x_i,y_i)$的输出$y_i$看作是是一个mean为$wx_i$，方差为$1/\lambda$的服从高斯分布的随机变量。根据MLE可以求解出标准的Least mean squre目标函数。如果考虑$w$的先验概率服从多元高斯分布的话，根据MAP可以求解出加上L2 regularization的Least mean squre目标函数。而PRML 1.2.6则给出了regression问题，对应的bayesian inference的方法。

Optional reading
- MLaPP 2.1/2.2/2.3
- MLaPP 3.1/3.2
- http://www.cs.cmu.edu/~tom/mlbook/Joint_MLE_MAP.pdf
- http://www.cs.columbia.edu/~blei/fogm/2016F/doc/models.pdf

### 和文本处理相关的常用概率分布

#### 学习材料

- PRML 2.1/2.2/2.4.2
- Parameter estimation for text analysis 中的 **3 Conjugate distributions**
http://www.arbylon.net/publications/text-est2.pdf
- My Notes 
https://www.scribd.com/document/388021540/Notes-on-Beta-and-Dirchilet-Distribution

#### 学习要点

- 硬币：Bernoulli - Binomial - Beta,   骰子：Categorical - Multinomial - Dirchilet
在我们大学概率课本说的抛硬币的**Bernoulli distribution**，其中参数$\theta$(正面出现的概率)是一个未知的固定的值，但是在bayesian方法（例如文本处理相关的应用中），这个$\theta$不是一个固定值，而是服从Beta分布的随机变量。这个Beta分布的参数$(a,b)$我们称为hyperparameter。文本处理的涉及的一个最常见的基本步骤就是丢骰子（有很多面的骰子），例如unigram语言模型中一个词出现的概率，可以表示为投一个n（词典总词数）面的骰子，骰子每面出现的概率对应词典中一个词出现的概率。骰子每个面出现的概率服从**Categorical**分布(有些人也习惯用**Multinomial**分布，但严格说不严谨），也就是每个面的概率$\theta_1+\theta_2+...+\theta_n=1$。这里$\theta= (\theta_1,\theta_2,....,\theta_n)$就是这个Categorical分布的参数。 $(\theta_1,\theta_2,....,\theta_n)$服从**Dirchilet**分布。Dirchilet分布的参数$(\alpha_1,\alpha_2,....,\alpha_n)$我们称为hyperparameter。

- 需要理解所谓“概率分布的参数的概率分布”，什么是**simplex**

- 什么是共轭分布(Conjugate distributions)。 文本处理常见的场景: likelihood $p(X|\theta)$是一个Categorical分布，例如unigram的语言模型。参数先验$p(\theta)$是Dirchilet分布。Categorical分布和Dirchilet分布共轭。参数的后验分布$p(\theta|X)$也是Dirchilet分布。为何引入这样的共轭分布，为了简化计算而已！

Optional reading
- MLaPP 3.3/3.4

#### 练习1
到这里基本bayesian inference的框架的学习告一段落，请大家用上面学习的知识详细推导下面的公式是如何得到的
- 没有smoothing的基本NB文本分类方法
- 以及加上了Laplace Smoothing扩展的NB分类方法

提示：Lagrange multiplier是文本处理，信息检索中非常常用的方法，smoothing是由MAP还是fully bayesian方法得到的呢？

## Graphical Model 基础

### Bayesian networks (DAG)

#### 学习材料

- PRML 8.1/8.2
- 常见模型介绍
https://www.scribd.com/document/388036019/常见概率图模型-pdf

#### 学习要点
- Graphical model和原始的chain rule相比简化在哪里，参数数量与完整的joint distribution的概率表相比减少了多少？
- D-seperation和Markov Blanket一定要仔细理解掌握（稍后要将这些原则实际运用到的topic model例如LDA分析中，而不只是书本中的toy example，这样才会融汇贯通）

Optional reading
- Tom Mitchell的lecture notes和视频 (Graphical Model 1/2)
http://www.cs.cmu.edu/~tom/10701_sp11/lectures.shtml
-Blei's lecture notes: Basics of Graphical Models
http://www.cs.columbia.edu/~blei/fogm/2016F/doc/graphical-models.pdf
- Jordan未出版的教材/notes

### Markov Random Field (MRF)

#### 学习材料
- PRML 8.3

#### 学习要点
无向图暂时不作为重点讨论内容，可以先略过

### Conditional Randon Field (CRF)

#### 学习材料

- Michael Collins的notes和他在coursera上的nlp课程
http://www.cs.columbia.edu/~mcollins/

#### 学习要点
CRF实际也就是log-linear model，实际应用主要是设计适合当前应用的特征工程，虽然理论上是一种graphical model，但是实际应用中更类似softmax，softmax可以看作是CRF的一个特例。（https://www.quora.com/What-is-the-difference-between-maximum-entropy-model-and-multiclass-logistic-Softmax-regression-model）

CRF不是generative model而是无向图discriminative model，但在信息提取中使用广泛，所以这里也简略提及。

### Inference方法

#### 学习要点
对于文本处理，PRML第8章中的inference方法，尤其是exact inference方法基本都用不上。
我PhD研究作model-based diagnosis可以使用基于Joint-tree的exact inference，是因为通常物理或者电子系统可以模块化，变为node数量为百/千量级的inference问题，但是文本处理涉及的node数基本为百万/亿级的高维空间，所以只能使用Approximate inference方法，更具体的说就是MCMC和VI两种方法。

附带说一下，高维（更多变量）除了会导致计算复杂，高维空间里还有很多和日常经验相悖的有趣特性，可以参阅
- PRML 1.4 The curse of dimensionality
- [Geometry of high-dimensional space](https://www.cs.cmu.edu/~venkatg/teaching/CStheory-infoage/chap1-high-dim-space.pdf)

## 基于采样的近似推理方法

### Sampling方法介绍

#### 学习材料
- Eric Xing的Lecture 16/17的notes和videos (2014年）
http://www.cs.cmu.edu/~epxing/Class/10708-14/lecture.html

随机Sampling方法最初来源于统计物理学家从事原子弹的研究。

lecture 16是介绍sampling方法一步步发展完善的来龙去脉，这部分介绍的方法不适合高维数据的处理，学习这部分主要是理解sampling的基本原理和思路。对于文本处理这样的高维数据，实际上都是使用lecture 17中的MCMC方法。其中的Gibbs sampling是最常用的方法一定要仔细理解掌握。

不过这里的sampling方法例如importance sampling之类在reinforcement learning等领域其实应用颇多。

optional reading 
- PRML 11.1/11.2/11.3
- Daphne Koller的coursera中的MCMC部分

### 实例： LDA的使用Gibbs sampling的推导
- 我的notes
https://www.scribd.com/document/388013665/LDA用Gibbs-Sampling的简明推导
https://www.scribd.com/document/388021491/Gibbs-Sampling-for-LDA-图释
https://www.scribd.com/document/388028761/LDA总结
https://www.scribd.com/document/388028709/Notes-on-LDA-With-Gibbs-Sampling

需要理解什么是Collapsed Gibbs sampling，以及为何要使用？

Optional Reading
- Blei的lecture notes

Notes: 和embedding类似，如果将基于unigram的topic model扩展到支持更有可读性的phrase-based topic model，是一个值得研究的方向，目前已经有些相关研究，但还有很多改进的空间。

## EM 方法


之所以在这里讲EM，除了EM本身很重要的概率模型的常用方法，也是semi-supervised常用的方法之一。

同时是因为EM和VI关系密切，算是学习VI的必备的知识，所以将两者放在一起讨论。

要通过各种具体的应用实例来掌握EM这个通用的框架。

### 基本原理
- 我的Notes
https://www.scribd.com/document/388031036/Notes-on-Jensen-s-Inequality
https://www.scribd.com/document/388031037/Notes-on-EM-Algorithm-in-PRML-pdf
https://www.scribd.com/document/388031035/Notes-on-EM-pdf
https://www.scribd.com/document/388031031/Notes-on-Compact-representation-of-EM-pdf
https://www.scribd.com/document/388031033/Notes-on-Expectation-Maximization-EM-of-Mixture-Models-pdf

Optional reading
- EM算法的九层境界：​Hinton和Jordan理解的EM算法
https://mp.weixin.qq.com/s/6qThDxoZZcEi8hDwHYN3Ag

### 实例: 简单的例子
- 我的Notes
https://www.scribd.com/document/388031161/Notes-on-a-Simple-Example-of-EM

### 实例: GMM
- 我的Notes
https://www.scribd.com/document/388031034/Notes-on-GMM-and-EM-pdf

### 实例: Naive Bayes
- 我的Notes
https://www.scribd.com/document/388031029/Notes-on-EM-with-Naive-Bayes-pdf

### 实例: pLSA
- 我的Notes
https://www.scribd.com/document/388031030/Notes-on-EM-with-pLSA-pdf
https://www.scribd.com/document/388031032/Notes-on-Probabilistic-Latent-Semantic-Analysis-pdf

### 实例: HMM
- Xu Yida的notes和videos

Optional reading
- Ng的EM/GMM notes

UIUC的Zhai做了很多基于pLSA的工作，他在SIGIR 2017/2018都有关于**Probabilistic Topic Models**的tutorial，他讲到的内容本提纲也基本全部都会覆盖到。另外他提出的杰出的信息检索模型probabilistic language model实际和pLSA在同一数学框架上的，可以一起学习。另外Zhai在Coursera上有两门IR的课很不错。
- my notes
https://www.scribd.com/document/388088568/Notes-on-Language-Model-for-Information-Retrieval

## Variational inference

### 基本原理
- 我的Notes
https://www.scribd.com/document/388036022/Notes-on-Expectation-Maximization-and-Variational-Inference-pdf
https://www.scribd.com/document/388036017/Notes-on-Varational-Inference-pdf
https://www.scribd.com/document/388036021/VI简明推导-pdf


### 简单实例
- My notes
https://www.scribd.com/document/388036023/Examples-of-Variational-Inference-With-Gaussian-Gamma-Distribution


### Exponential family
- My notes
https://www.scribd.com/document/388022320/Exponential-Family-Related-to-LDA
https://www.scribd.com/document/388036020/Complete-conditionals-in-LDA-pdf
- PRML 2.4.1/2.4.2 

### 实例: LDA 
- 我的Notes
https://www.scribd.com/document/388036016/Variational-Inference-for-LDA-pdf


Notes: 所有的这些Supervised方法都有对应的unsupervised的方法，也有full bayesian和非完整bayesian的方法。
Gaussian discriminant analysis VS GMM
Naive Bayes for classification VS Naive Bayes for topic model

## Nonparametric Bayesian Methods

### Dirchilet process

### Chinese Restaurant 

### Indian Buffet

### HDP

## Deep Generative models

### VAE

### GAN

### GLOW

### Recent tutorials on Deep Generative models

- **Deep Latent Variable Models of Natural Language**，EMNLP-2018， 2018/10/31
 by  [Alexander Rush](http://people.seas.harvard.edu/~srush), [Yoon Kim](http://www.people.fas.harvard.edu/~yoonkim), and [Sam Wiseman](https://swiseman.github.io/)

- **Deep|Bayes Summer School 2018**
http://deepbayes.ru/

- **GAN**， MLSS-2018, Microsoft Research, 2018/08/27
https://github.com/nowozin/mlss2018-madrid-gan

- **Bayesian Deep Learning**，MLSS-2018, Shakir Mohamed, Deepmind, 2018/08/27
https://github.com/danielhernandezlobato/MLSS2018_Madrid/blob/master/mohamed.pdf?raw=true

- **Bayesian Optimization and Prob. Numerics**, MLSS-2018, Oxford, 2018/08/27
https://github.com/danielhernandezlobato/MLSS2018_Madrid/blob/master/osborne1.pdf?raw=true
https://github.com/danielhernandezlobato/MLSS2018_Madrid/blob/master/osborne2.pdf?raw=true
https://github.com/danielhernandezlobato/MLSS2018_Madrid/blob/master/osborne3.pdf?raw=true


- **Deep Bayesian Learning and Understanding**, COLING-2018, 2018/08/20
https://drive.google.com/file/d/1KUMNitW4Ds_8a4IjEvLdCnnUrVoMMc12/view

- **Variational Inference and Deep Generative Models**, ACL-2018, 2018/7/15
https://github.com/philschulz/VITutorial

- **Variational Bayes and beyond: Bayesian inference for big data**, ICML-2018, 2018/07/10
http://www.tamarabroderick.com/tutorial_2018_icml.html

- **Deep Generative Models**, Stanford, IJCAI-2018, 2018/07/13, 
https://ermongroup.github.io/generative-models/

- **Variational Inference: Foundations and Modern Methods**, Blei, NIPS-2016, 2016/12
https://media.nips.cc/Conferences/2016/Slides/6199-Slides.pdf
https://www.youtube.com/watch?v=ogdv_6dbvVQ

## 关于参考资料

对于Graphical model的课程资料，我个人感觉入门比较好的有CMU的Tom Mitchell的讲授10-701中相关的几个章节，比较深入的课程比较好的是Eric Xing在CMU讲述的10-708。这些都有讲义和课堂视频的。Eric Xing在上课时就明确说了这门课是很难的，课后需要花更多的时间去学习。Xing的课程覆盖面很完整，不过我们不需要开始就全部掌握，我们可以从最必要的一部分开始。但是作为完整参考资料是非常好的。

Coursera中也有stanford的Daphne Koller的相关课程，不过我个人更喜欢CMU的课程。
<!--stackedit_data:
eyJoaXN0b3J5IjpbLTEzMTM3Nzk4MDIsNjM4MTc2MDU2LDYzOD
E3NjA1NiwzOTYxNjExODYsLTIwMDQ4OTc4OTIsMjA4NjgxODQ2
MiwtMTY3MjQ3MDczNCwtMTg0Nzk5MzUyMCwtMjk3MzU2MTA0LC
0yMTIyNTg2NTU0LDE3ODM2Mjc2NDUsODYzNTk5NDUxLDcwNzMx
NTc5NSw1OTM1MTEwMDksLTIxNDU1OTU4NDYsNjQ2MzIxNTM5LD
M2NTk3NjE2LDYwODEzNjc4NCwtMTA0MTU0MTgwMywtNDc5ODQ2
MDc1XX0=
-->