# TensorFrames user guide


TensorFrames (TensorFlow on Spark Dataframes) lets you manipulate Spark's DataFrames with TensorFlow programs.

> This package is highly experimental and is provided as a technical preview only.


Officially supported Spark versions: 1.6+

This user guide helps you run some simple examples with the python and scala interface.


Core API
---------

The core API provides some primitives to express transformation of DataFrames using TensorFlow programs. These programs
can be written in python using the official TensorFlow API, in Scala using TensorFrames, or directly by passing a
protocol buffer description of the operations graph.

The most simple way of using TensorFrames in a python program is to import TensorFlow and TensorFrames into PySpark:

```python
import tensorflow as tf
import tensorframes as tfs
```

Additionally, this guide will make use of the following imports from PySpark:

```python
from pyspark.sql import Row
from pyspark.sql.functions import *
```

### Basic concepts


At its core, TensorFlow expresses operations on __tensors__: homogeneous data structures that consist in an array and a shape.
They can be interpreted as a generalization of vectors and matrices:
 - a scalar (real or integer) is a tensor of dimension zero,
 - a vector is a tensor of one dimension,
 - a matrix is a tensor of two dimensions
and so on. Tensors of an order higher than four are usually less common and they are not well-supported right now in TensorFrames.
For more information about tensors, the [TensorFlow tutorial](https://www.tensorflow.org/versions/r0.7/resources/dims_types.html)
 contains extensive documentation.

In Spark SQL, tensors are represented as single values, as arrays or as arrays of arrays (or arrays of arrays of arrays, etc.).
Consider the following table:

| x |    y       |
| - | ---------- |
| 1 | [1.1, 1.2] |
| 2 | [2.1, 2.2] |


x | y
--- | ---
1 | [1.1 1.2]


### Mapping



### Reducing



### Aggregation



Using a different version of TensorFlow
----------------------------------------