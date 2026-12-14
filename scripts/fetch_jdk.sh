#!/usr/bin/env bash
# 准备 Pyserini 需要的 JDK 21（在计算服务器 上执行）。
#
# 服务器不能直接 apt install，所以只下载 deb 包解到用户目录，
# 再把 /etc 下的绝对符号链接改成实体文件，让 JVM 从用户目录就能找到配置。
# 结束后把 JAVA_HOME 写进 java-home.txt，其余脚本都从这里读。
set -euo pipefail
mkdir -p "$HOME/.local/jdks"
cd "$HOME/.local/jdks"

# 固定版本，避免上游升级后行为漂移
apt-get download openjdk-21-jre-headless=21.0.13.1+2-1~22.04.1
dpkg-deb -x openjdk-21-jre-headless_21.0.13.1+2-1~22.04.1_amd64.deb java21
printf '%s\n' "$PWD/java21/usr/lib/jvm/java-21-openjdk-amd64" > java-home.txt

# 修链接：指向 /etc/... 的符号链接在解包环境里会失效，复制成实体文件
python3 - <<'PYTHON'
from pathlib import Path
import shutil

root = Path.home() / '.local/jdks/java21'
for path in (root / 'usr/lib/jvm').rglob('*'):
    if not path.is_symlink():
        continue
    target = path.readlink()
    source = root / str(target).lstrip('/')
    if str(target).startswith('/etc/') and source.is_file():
        path.unlink()
        shutil.copy2(source, path)
PYTHON
