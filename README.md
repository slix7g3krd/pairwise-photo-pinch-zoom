# pairwise-photo-pinch-zoom

## 领域

应用开发

## 主题

图片手势缩放与边界

## 说明

缩放按手势结束保持、位移按缩放换算、旋转按边界回正。

## 目录

- `mobile/__init__.py`
- `mobile/pinchzoom.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_pinchzoom.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
