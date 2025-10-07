A SOTA matrix multiply on an Apple M2 GPU.

```
async_copy.metal:
        4096x4096 matmul
        average time (seconds): 0.06110496803497275
Metal Performance Shaders:
        4096x4096 matmul
        average time (seconds): 0.06666958334648775
```

You can read about how it works [here](https://percisely.xyz/gemm).
To run it make sure you're using an M-series processor, then
```
pip install -r requirements.txt
```
then,
```
python3 matmul.py
```

`async_copy.py` is benchmark for the `simdgroup_async_copy`
instruction.
