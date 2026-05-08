# 驾驶疲劳监测 Demo 启动指南

## 快速启动
```bash
# 安装依赖
pip install -r demo/requirements_demo.txt

# 启动服务（从项目根目录）
python demo/app.py

# 浏览器访问
open http://localhost:5000
```

## 使用说明
1. 页面左侧仪表盘显示实时疲劳等级（0-3）
2. 右侧"Demo 模式切换"可手动模拟不同疲劳状态
3. 中央时序图显示疲劳等级历史变化
4. 出现2级或3级疲劳时自动触发红色预警横幅

## 接入真实设备
修改 `demo/app.py` 中的 `initialize()` 函数，
将 `signal_source` 替换为真实脑电采集设备的数据流接口。
