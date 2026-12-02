"""pytest 公共配置：把 pythonProject 和 webui 加入 sys.path。

项目代码同时存在 `webui.agent` 包导入和 `import variants` 两种风格，
与页面/评估脚本保持一致。
"""

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
for _p in (BASE, BASE / "webui"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
