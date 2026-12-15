"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    l=1
    if isinstance(shape, list):
        if len(shape)== 0 : 
            return 1 
        else : 
            for i in shape : 
                l=l*i
    elif isinstance(shape, tuple):
        if len(shape)== 0 : 
            return 1 
        else :
            for i in shape : 
                l=l*i
    return l

# Step 2 - argsort
def argsort(values):
    pairs = list(enumerate(values))
    sorted_pairs = sorted(pairs, key=lambda pair: pair[1])
    l=[]
    for i in sorted_pairs: 
        l.append(i[0])
    return l

# Step 3 - make_op_enums
from enum import Enum

def make_op_enums():
    class UnaryOps(Enum):
        NEG = 1
        RELU = 2
        LOG = 3
        EXP = 4
        SQRT = 5
        SIGMOID = 6

    class BinaryOps(Enum):
        ADD = 1
        SUB = 2
        MUL = 3
        DIV = 4
        CMPLT = 5
        MAX = 6

    class ReduceOps(Enum):
        SUM = 1
        MAX = 2

    class MovementOps(Enum):
        RESHAPE = 1
        EXPAND = 2
        PERMUTE = 3

    return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
import numpy as np 
class LazyBuffer:
    def __init__(self, np_array):
        self._np=np.array(np_array)
        self.shape=self._np.shape
        self.dtype=self._np.dtype

# Step 5 - lazybuffer_const
def const(value, shape):
    _np=np.full(shape,value , dtype=np.float32)
    return LazyBuffer(_np)

LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    rng = np.random.default_rng(seed)
    arr= LazyBuffer(rng.random(shape, dtype=np.float32))
    return arr

# Step 7 - lazybuffer_unary_e
def e(self, op):
    x=self._np
    if op==UnaryOps.NEG:
        result=-1*x
    elif op==UnaryOps.RELU:
        result=np.maximum(x,0)
    elif op==UnaryOps.EXP:
        result=np.exp(x)
    elif op==UnaryOps.SQRT:
        result=np.sqrt(x)
    elif op==UnaryOps.SIGMOID:
        result=1/(1+np.exp(-x))
    elif op == UnaryOps.LOG:
        result = np.log(x)
    return LazyBuffer(result)
LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    x=self._np
    y=other._np
    if op==BinaryOps.ADD:
        result=x+y
    elif op==BinaryOps.SUB:
        result=x-y
    elif op==BinaryOps.MUL:
        result=x*y
    elif op==BinaryOps.DIV:
        result=x/y
    elif op==BinaryOps.CMPLT:
        result = (x < y).astype(np.float32)
    elif op==BinaryOps.MAX:
        result=np.maximum(x,y)
    return LazyBuffer(result)

# Step 9 - lazybuffer_r
def r(self, op, axis):
    x = self._np
    if op == ReduceOps.SUM:
        result = np.sum(x, axis=axis, keepdims=True)
    elif op == ReduceOps.MAX:
        result = np.max(x,axis=axis , keepdims=True)
    return LazyBuffer(result)

LazyBuffer.r = r

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    x=self._np
    x= x.reshape(new_shape)
    return LazyBuffer(x)

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    x=self._np
    x=np.broadcast_to(x, new_shape)
    return LazyBuffer(x)

# Step 12 - lazybuffer_permute
def permute(self, order):
    x=self._np
    x=np.transpose(x,order)
    return LazyBuffer(x)

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        self.requires_grad=False
        self.needs_input_grad=[t.requires_grad for t in tensors]
        for i in self.needs_input_grad : 
            if i== True : 
                self.requires_grad= True 
                self.parents=tensors
                break 
            elif i==None : 
                self.requires_grad= None

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"forward not implemented for {type(self)}")

    def backward(self, *args, **kwargs):
        raise NotImplementedError(f"backward not implemented for {type(self)}")

    Function.forward = forward
    Function.backward = backward

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    ctx = cls(*tensors)
    ret = ctx.forward(*[t.lazydata for t in tensors], **kwargs)
    out = Tensor(ret, requires_grad=ctx.requires_grad)
    if ctx.requires_grad:
        out._ctx = ctx
    return out

# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
class Neg(Function):
    def forward(self, x):
        return x.e(UnaryOps.NEG)

    def backward(self, grad_output):
        return grad_output.e(UnaryOps.NEG)

# Step 17 - Relu
UnaryOps, BinaryOps, ReduceOps, MovementOps = make_op_enums()
class Relu(Function):
    def forward(self, x):
        self.ret = x.e(UnaryOps.RELU)         
        return self.ret

    def backward(self, grad_output):
        zeros = LazyBuffer.const(0, self.ret.shape)
        mask = lazybuffer_binary_e(zeros, BinaryOps.CMPLT, self.ret)
        return lazybuffer_binary_e(mask, BinaryOps.MUL, grad_output)

# Step 18 - Log
class Log(Function):
    def forward(self, x):
        self.x = x
        return x.e(UnaryOps.LOG)

    def backward(self, grad_output):
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.x)

# Step 19 - Exp
class Exp(Function):
    def forward(self, x):
        self.ret = x.e(UnaryOps.EXP)
        return self.ret

    def backward(self, grad_output):
        return lazybuffer_binary_e(grad_output, BinaryOps.MUL, self.ret)

# Step 20 - Sqrt
class Sqrt(Function):
    def forward(self, x):
       self.ret=x.e(UnaryOps.SQRT)
       return self.ret

    def backward(self, grad_output):
        zeros = LazyBuffer.const(1, self.ret.shape)
        mask = lazybuffer_binary_e(zeros, BinaryOps.DIV, self.ret)
        demi=LazyBuffer.const(1/2, self.ret.shape)
        mask1=lazybuffer_binary_e(demi, BinaryOps.MUL, mask)
        return lazybuffer_binary_e(mask1, BinaryOps.MUL, grad_output)

# Step 21 - Sigmoid
class Sigmoid(Function):
    def forward(self, x):
        self.ret=x.e(UnaryOps.SIGMOID)
        return self.ret

    def backward(self, grad_output):
        zeros = LazyBuffer.const(1, self.ret.shape)
        mask=lazybuffer_binary_e(zeros,BinaryOps.SUB, self.ret)
        mask1=lazybuffer_binary_e(self.ret,BinaryOps.MUL, mask)
        return lazybuffer_binary_e(mask1, BinaryOps.MUL, grad_output)

# Step 22 - Add
class Add(Function):
    def forward(self, x, y):
        return lazybuffer_binary_e(x , BinaryOps.ADD, y )

    def backward(self, grad_output):
        gx = None
        gy = None
        if self.needs_input_grad[0]:
            gx =grad_output
        if self.needs_input_grad[1]:
            gy = grad_output
        return gx, gy

# Step 23 - Sub
class Sub(Function):
    def forward(self, x, y):
        return lazybuffer_binary_e(x , BinaryOps.SUB, y )

    def backward(self, grad_output):
        gx = None
        gy = None
        if self.needs_input_grad[0]:
            gx =grad_output
        if self.needs_input_grad[1]:
            minus_one= LazyBuffer.const(-1, grad_output.shape)
            gy = lazybuffer_binary_e(grad_output , BinaryOps.MUL, minus_one)
        return gx, gy

# Step 24 - Mul
class Mul(Function):
    def forward(self, x, y):
        self.x=x
        self.y=y
        return lazybuffer_binary_e(x , BinaryOps.MUL, y )

    def backward(self, grad_output):
        gx = None
        gy = None
        if self.needs_input_grad[0]:
            gx =lazybuffer_binary_e(grad_output , BinaryOps.MUL, self.y )
        if self.needs_input_grad[1]:
            gy =lazybuffer_binary_e(grad_output , BinaryOps.MUL, self.x )
        return gx, gy

# Step 25 - Div
class Div(Function):
    def forward(self, x, y):
        self.x=x
        self.y=y
        return lazybuffer_binary_e(x , BinaryOps.DIV, y )

    def backward(self, grad_output):
        gx = None
        gy = None
        if self.needs_input_grad[0]:
            gx =lazybuffer_binary_e(grad_output , BinaryOps.DIV, self.y )
        if self.needs_input_grad[1]:
            minus_one= LazyBuffer.const(-1, self.x.shape)
            ones=LazyBuffer.const(1, self.y.shape)
            neg_x=lazybuffer_binary_e(minus_one , BinaryOps.MUL, self.x )
            inv_y=lazybuffer_binary_e(ones, BinaryOps.DIV, self.y )
            inv_y2=lazybuffer_binary_e(inv_y, BinaryOps.DIV, self.y )
            local_grad=lazybuffer_binary_e(inv_y2, BinaryOps.MUL, neg_x )
            gy =lazybuffer_binary_e(grad_output , BinaryOps.MUL, local_grad)
        return gx, gy

# Step 26 - sum_function_forward
class Sum(Function):
    def forward(self, x, axis):
        self.input_shape = x.shape
        self.axis = axis
        return  r(x,ReduceOps.SUM,axis)

# Step 27 - sum_function_backward
def backward(self, grad_output):
    return  expand(grad_output, self.input_shape)

# Step 28 - max_function_forward
class Max(Function):
    def forward(self, x, axis):
        self.x = x
        self.input_shape = x.shape
        self.axis = axis
        self.ret = r(x, ReduceOps.MAX, axis)
        return self.ret

# Step 29 - max_function_backward
def max_backward(self, grad_output):
    max_expanded = expand(self.ret, self.x.shape)
    ones = LazyBuffer.const(1, self.x.shape)

    lt = lazybuffer_binary_e(self.x, BinaryOps.CMPLT, max_expanded)
    gt = lazybuffer_binary_e(max_expanded, BinaryOps.CMPLT, self.x)

    not_lt = lazybuffer_binary_e(ones, BinaryOps.SUB, lt)
    not_gt = lazybuffer_binary_e(ones, BinaryOps.SUB, gt)
    mask = lazybuffer_binary_e(not_lt, BinaryOps.MUL, not_gt)

    count = r(mask, ReduceOps.SUM, self.axis)
    count_expanded = expand(count, self.x.shape)

    grad_expanded = expand(grad_output, self.x.shape)
    share = lazybuffer_binary_e(grad_expanded, BinaryOps.DIV, count_expanded)
    return lazybuffer_binary_e(mask, BinaryOps.MUL, share)

Max.backward = max_backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        self.input_shape = x.shape
        return LazyBuffer(x._np.reshape(shape))    

    def backward(self, grad_output):
        return LazyBuffer(grad_output._np.reshape(self.input_shape))

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    ctx.input_shape = x.shape
    return LazyBuffer(np.broadcast_to(x._np, shape))

# Step 32 - expand_function_backward
def expand_function_backward(ctx, grad_output):
    input_shape = ctx.input_shape
    grad = grad_output._np
    ndim_diff = len(grad.shape) - len(input_shape)
    aligned_shape = (1,) * ndim_diff + tuple(input_shape)
    axes = tuple(
        i for i, (a, b) in enumerate(zip(aligned_shape, grad.shape))
        if a == 1 and b != 1
    )
    if axes:
        grad = np.sum(grad, axis=axes, keepdims=True)
    return LazyBuffer(grad.reshape(input_shape))

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    def forward(ctx, x, order):
        ctx.order = order
        return permute(x,order)

    def backward(ctx, grad_output):
        return permute(grad_output,argsort(ctx.order))

    return forward, backward

# Step 34 - Tensor
class Tensor:
    def __init__(self, data, requires_grad=False,_ctx=None):
        if isinstance(data,LazyBuffer): 
            self.lazydata = data
        else : 
            self.lazydata=self.lazydata = LazyBuffer(np.array(data, dtype=np.float32))
        self.requires_grad=requires_grad
        self.grad=None
        self._ctx=_ctx
    @property
    def data(self):
        return self.lazydata

    @data.setter
    def data(self, value):
        if isinstance(value,LazyBuffer): 
            self.lazydata= value
        else : 
            self.lazydata=LazyBuffer(value)

    @property
    def shape(self):
        return self.lazydata.shape

    @property
    def dtype(self):
        return self.lazydata.dtype

    def numpy(self):
        return self.lazydata._np

# Step 35 - tensor_from_data
def tensor_from_data(data, requires_grad=False):
    if isinstance(data,LazyBuffer): 
        return Tensor(data,requires_grad)
    else: 
        data=LazyBuffer(np.array(data, dtype=np.float32))
        return Tensor(data,requires_grad)

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    def zeros_fn(shape):
        return Tensor(LazyBuffer.const(0,shape),requires_grad=False)

    def ones_fn(shape):
        return Tensor(LazyBuffer.const(1,shape),requires_grad=False)

    def full_fn(shape, value):
        return Tensor(LazyBuffer.const(value,shape),requires_grad=False)

    return zeros_fn, ones_fn, full_fn

# Step 37 - tensor_randn
def tensor_randn(shape, requires_grad=False, seed=None):
    u = rand((2,) + tuple(shape), seed)._np  
    u1 = 1.0 - u[0]     
    u2 = u[1]
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return Tensor(LazyBuffer(z.astype(np.float32)), requires_grad=requires_grad)

# Step 38 - build_topological_order
def build_topological_order(tensor):
    order = []
    visited = set()

    def visit(t):
        if t in visited:  
            return
        visited.add(t)
        if t._ctx is not None:  
            for p in t._ctx.parents:  
                visit(p)
        order.append(t)  

    visit(tensor)
    return order

# Step 39 - tensor_backward
def tensor_backward(root):
    ones= LazyBuffer.const(1,root.shape)
    root.grad=Tensor(ones,requires_grad=False,_ctx=None)
    for t in reversed(build_topological_order(root)): 
        if t._ctx is None : 
            continue 
        grads=t._ctx.backward(t.grad.lazydata)
        if not isinstance(grads, tuple):
            grads = [grads]
        for p, g in zip(t._ctx.parents, grads):
            if g is None or not p.requires_grad:
                continue
            if p.grad is None:
                p.grad = Tensor(g,requires_grad=False,_ctx=None)              
            else:
                tensor=lazybuffer_binary_e(p.grad.lazydata, BinaryOps.ADD, g)
                p.grad = Tensor(tensor,requires_grad=False,_ctx=None)

# Step 40 - bind_unary_tensor_methods
def bind_unary_tensor_methods():
    return {
        'neg':  lambda t:Neg.apply(t),
        'relu':    lambda t:Relu.apply(t),
        'log':     lambda t:Log.apply(t),
        'exp':     lambda t:Exp.apply(t),
        'sqrt':    lambda t:Sqrt.apply(t),
        'sigmoid': lambda t:Sigmoid.apply(t)
    }

# Step 41 - broadcasted
class Expand(Function):
    def forward(self, x, shape):
        return expand_function_forward(self, x, shape)

    def backward(self, grad_output):
        return expand_function_backward(self, grad_output)
def broadcasted(x, y):
    n = max(len(x.shape), len(y.shape))
    sx = (1,) * (n - len(x.shape)) + tuple(x.shape)
    sy = (1,) * (n - len(y.shape)) + tuple(y.shape)

    if sx != tuple(x.shape):
        x = Reshape.apply(x, shape=sx)
    if sy != tuple(y.shape):
        y = Reshape.apply(y, shape=sy)

    def pick(a, b):
        if a == b or b == 1:
            return a
        if a == 1:
            return b
        raise ValueError(f"cannot broadcast {sx} with {sy}")

    common = tuple(pick(a, b) for a, b in zip(sx, sy))

    if tuple(x.shape) != common:
        x = Expand.apply(x, shape=common)
    if tuple(y.shape) != common:
        y = Expand.apply(y, shape=common)
    return x, y

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    def make(fn_cls):
        def method(self, other):
            x, y = broadcasted(self,other)                 
            return fn_cls.apply(x, y)                
        return method

    Tensor.add = make(Add)
    Tensor.sub = make(Sub)
    Tensor.mul = make(Mul)
    Tensor.div = make(Div)

    Tensor.__add__ = Tensor.add
    Tensor.__sub__ = Tensor.sub
    Tensor.__mul__ = Tensor.mul
    Tensor.__truediv__ = Tensor.div
bind_binary_tensor_methods()

# Step 43 - bind_movement_tensor_methods
def bind_movement_tensor_methods():
    class Expand(Function):
        def forward(self, x, shape):
            return expand_function_forward(self, x, shape)

        def backward(self, grad_output):
            return expand_function_backward(self, grad_output)
    class Permute(Function):
        def forward(self, x, order):
            self.order = order
            return permute(x,order)
        def backward(self, grad_output):
            return permute(grad_output,argsort(self.order))
    def as_tuple(args): 
        if len(args)== 1 and isinstance(args[0],tuple):
            return tuple(args[0])
        elif len(args)== 1 and isinstance(args[0],list) : 
            return tuple(args[0])
        else : 
            return args 
    return {
        'reshape': lambda self, *args: Reshape.apply(self, shape=as_tuple(args)),
        'expand':  lambda self, *args: Expand.apply(self, shape=as_tuple(args)),
        'permute': lambda self, *args: Permute.apply(self, order=as_tuple(args)),
    }

# Step 44 - bind_reduce_tensor_methods
Sum.backward = backward

def bind_reduce_tensor_methods():
    def _normalize_axes(axis, ndim):
        if axis is None:
            axes = tuple(range(ndim))
        elif isinstance(axis, int):
            axes = (axis,)
        else:
            axes = tuple(axis)
        norm = tuple(a + ndim if a < 0 else a for a in axes)
        for a in norm:
            if a < 0 or a >= ndim:
                raise ValueError(f"axis {axis} out of bounds for tensor of dim {ndim}")
        if len(set(norm)) != len(norm):
            raise ValueError(f"duplicate axes in {axis}")
        return norm

    def _reduce(self, fn_cls, axis=None, keepdim=False):
        ndim = len(self.shape)
        axes = _normalize_axes(axis, ndim)
        kept_shape = tuple(1 if i in axes else d for i, d in enumerate(self.shape))
        reduced_shape = tuple(d for i, d in enumerate(self.shape) if i not in axes)
        out = fn_cls.apply(self, axis=axes)
        if not keepdim:
            out = Reshape.apply(out, shape=reduced_shape)
        return out

    Tensor.sum = lambda self, axis=None, keepdim=False: _reduce(self, Sum, axis=axis, keepdim=keepdim)
    Tensor.max = lambda self, axis=None, keepdim=False: _reduce(self, Max, axis=axis, keepdim=keepdim)
bind_reduce_tensor_methods()

# Step 45 - tensor_mean
Sum.backward = backward
def tensor_mean(x, axis=None, keepdim=False):
    ndim = len(x.shape)
    if axis is None:
        axes = tuple(range(ndim))
    elif isinstance(axis, int):
        axes = (axis + ndim if axis < 0 else axis,)
    else:
        axes = tuple(a + ndim if a < 0 else a for a in axis)

    nom = x.sum(axis=axis, keepdim=keepdim)
    taille = tuple(x.shape[i] for i in axes)
    dem = prod(taille)
    return nom.div(tensor_from_data(dem))

# Step 46 - tensor_transpose
def tensor_transpose(x, ax1=-2, ax2=-1):
    ax1 = ax1 + len(x.shape) if ax1 < 0 else ax1
    ax2 = ax2+len(x.shape)if ax2<0 else ax2
    order = list(range(len(x.shape)))
    order[ax1],order[ax2]=order[ax2],order[ax1]
    order=tuple(order)
    if hasattr(x, "permute"):
        return x.permute(order)
    return Permute.apply(x, order=order)

# Step 47 - tensor_matmul_2d
def tensor_matmul_2d(a, b):
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError(f"Incompatible shapes for 2D matmul: {a.shape} and {b.shape}")
    a_3d =  Reshape.apply(a, shape=(m,k,1))
    a_s= Expand.apply(a_3d, shape=(m,k,n))
    b_3d =  Reshape.apply(b, shape=(1,k,n))
    b_s=Expand.apply(b, shape=(m,k,n))

    prod_3d =Mul.apply(a_s, b_s)
    return prod_3d.sum(axis=1, keepdim=False)

# Step 48 - tensor_softmax
def tensor_softmax(x, axis=-1):
    m = x.max(axis=axis,keepdim=True)
    diff=Sub.apply(x,m)
    exps=Exp.apply(diff)
    s=exps.sum(axis=axis, keepdim=True)
    return Div.apply(exps,s)

# Step 49 - tensor_log_softmax
class ToFloat64(Function):
    def forward(self, x):
        self.in_dtype = x.dtype
        return LazyBuffer(x._np.astype(np.float64))

    def backward(self, grad_output):
        return LazyBuffer(grad_output._np.astype(self.in_dtype))


def tensor_log_softmax(x, axis=-1):
    m = x.max(axis=axis, keepdim=True)
    diff = x - m
    s = Exp.apply(diff).sum(axis=axis, keepdim=True)
    out = diff - Log.apply(s)
    return ToFloat64.apply(out)

# Step 50 - sparse_categorical_cross_entropy
def sparse_categorical_cross_entropy(logits, labels):
    if isinstance(logits,Tensor)== False : 
        logits=tensor_from_data(logits,requires_grad=False)
    n,c = logits.shape 
    log=tensor_log_softmax(logits, axis=-1)
    one_hot= np.zeros((n,c),dtype=np.float32)
    labels_np=np.asarray(labels,dtype=int)
    one_hot[np.arange(n), labels_np]=1.0
    one_hot=tensor_from_data(one_hot , requires_grad=False)
    
    result=Mul.apply(log,one_hot)
    result=result.sum(axis=-1)
    mean_log_prob = tensor_mean(result)
    return Neg.apply(mean_log_prob)

# Step 51 - Linear
class Linear:
    def __init__(self, in_features, out_features, seed=None):
        self.weight=tensor_randn((in_features,out_features) , requires_grad=True , seed=seed)
        self.bias = tensor_randn((out_features,), requires_grad=True, seed=seed)
        self.out= out_features

    def __call__(self, x):
        m=tensor_matmul_2d(x, self.weight )
        b=Reshape.apply(self.bias, shape=(1,self.out))
        b_1=Expand.apply(b, shape=m.shape )

        result=Add.apply(m,b_1)
        return result

    def parameters(self):
        return [self.weight , self.bias ]

# Step 52 - MLP
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        self.l1=Linear(in_features,hidden, seed=seed)
        self.l2=Linear(hidden,out_features,seed=seed)

    def __call__(self, x):
        if isinstance(x,Tensor)==False : 
            x=tensor_from_data(x,requires_grad=False)
        L1=self.l1(x)
        r=Relu.apply(L1)
        L2=self.l2(r)
        return L2

    def parameters(self):
        return self.l1.parameters()+self.l2.parameters()

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
    for p in parameters : 
        if p.grad != None  : 
            result = p.numpy() - p.grad.numpy()* learning_rate
            p.data=LazyBuffer(result)

# Step 54 - zero_grad
def zero_grad(parameters):
    for p in parameters : 
        p.grad = None

# Step 55 - make_toy_digit_dataset
def make_toy_digit_dataset(num_samples, seed=0):
    ligne0=[0,1,0, 1,0,1, 0,1,0]
    ligne1=[1,1,1, 0,1,0, 1,1,1]
    ligne2=[1,0,1, 1,1,1, 1,0,1]
    rng = np.random.RandomState(seed) 
    tirage1 = (rng.randint(0,3,size=num_samples)).astype(np.int64)
    tirage2=rng.randn(num_samples,9)*0.1 
    prototypes = np.array([ligne0, ligne1, ligne2], dtype=np.float32)
    X=(prototypes[tirage1]+tirage2).astype(np.float32) 
    return X ,tirage1

# Step 56 - accuracy
def accuracy(logits, labels):
    if isinstance(logits, Tensor):
        log = logits.numpy()
    else:
        log = np.asarray(logits)

    if isinstance(labels, Tensor):
        lbl = labels.numpy()
    else:
        lbl = np.asarray(labels)

    preds = np.argmax(log, axis=1)
    return float(np.mean(preds == lbl))

# Step 57 - train_mlp
def train_mlp(X, y, hidden=16, epochs=100, learning_rate=0.1, seed=None):
    # Convertir les données en NumPy pour récupérer les dimensions
    X_arr = X.numpy() if isinstance(X, Tensor) else np.asarray(X, dtype=np.float32)
    y_arr = y.numpy() if isinstance(y, Tensor) else np.asarray(y, dtype=np.int64)

    # Déterminer les dimensions du réseau
    in_features = X_arr.shape[1]
    out_features = int(np.max(y_arr)) + 1

    # Préparer le tenseur d'entrée
    X_tensor = X if isinstance(X, Tensor) else tensor_from_data(X_arr)

    # Construire le modèle
    model = MLP(in_features, hidden, out_features, seed=seed)

    parameters = model.parameters()
    losses = []

    # Entraînement
    for _ in range(epochs):
        zero_grad(parameters)

        # Forward
        logits = model(X_tensor)

        # Calcul de la loss
        loss = sparse_categorical_cross_entropy(logits, y_arr)

        # Backward
        tensor_backward(loss)

        # Mise à jour des paramètres
        sgd_step(parameters, learning_rate)

        # Enregistrer la loss
        losses.append(float(loss.numpy().item()))

    return model, losses

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

