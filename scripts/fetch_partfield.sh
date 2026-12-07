#!/bin/bash
# PartField(NVIDIA, NVIDIA License: 비상업 연구용) 모델 코드를 공식 저장소에서 받아 src/partfield 에 놓는다.
# 이 저장소는 PartField 코드를 포함하지 않는다. 원래 작업본과 같은 상태(아래 두 가지 수정)를 만든다.
#   1) encoder_pc.py: torch_scatter 의존 제거 -> 순수 PyTorch scatter_mean (scatter_add 기반, 결과 동일)
#   2) encoder_pc.py: dnnlib_util import 제거 (주석 처리된 프로파일러에만 쓰임)
#   + 패키지 import용 __init__.py 추가. 쓰는 것은 partfield/model/{triplane.py, model_utils.py, PVCNN/, UNet/} 뿐이다.
# usage: bash scripts/fetch_partfield.sh   (저장소 루트에서)
set -euo pipefail
COMMIT=${PARTFIELD_COMMIT:-373025dbd283bb44cc4a6dc78c99994dbc91de32}   # 확인한 upstream 커밋(2026-06-01). 원래 벤더링 시점 커밋은 기록 없음
ROOT=$(cd "$(dirname "$0")/.." && pwd); TMP=$(mktemp -d)
git clone -q https://github.com/nv-tlabs/PartField.git "$TMP/PartField"
git -C "$TMP/PartField" checkout -q "$COMMIT"
rm -rf "$ROOT/src/partfield"; mkdir -p "$ROOT/src/partfield"
cp -r "$TMP/PartField/partfield/model" "$ROOT/src/partfield/"
cp "$TMP/PartField/LICENSE" "$ROOT/src/partfield/LICENSE"
touch "$ROOT/src/partfield/__init__.py" "$ROOT/src/partfield/model/__init__.py" \
      "$ROOT/src/partfield/model/PVCNN/__init__.py" "$ROOT/src/partfield/model/UNet/__init__.py"
python3 - "$ROOT/src/partfield/model/PVCNN/encoder_pc.py" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
s = s.replace("from torch_scatter import scatter_mean #, scatter_max\n", "")
s = s.replace("from .dnnlib_util import ScopedTorchProfiler, printarr\n", '''

def scatter_mean(src, index, out):
    # pure-PyTorch replacement for torch_scatter.scatter_mean along the last dim
    # src: B x C x N, index: B x 1 x N, out: B x C x R (zeros)
    idx = index.expand(-1, src.size(1), -1)
    summed = out.scatter_add(-1, idx, src)
    cnt = torch.zeros_like(out[:, :1]).scatter_add(-1, index, torch.ones_like(src[:, :1]))
    return summed / cnt.clamp(min=1)
''')
assert "torch_scatter import scatter_mean #" not in s and "dnnlib_util" not in s.split("# @ScopedTorchProfiler")[0]
open(p, "w").write(s)
PY
rm -f "$ROOT/src/partfield/model/PVCNN/dnnlib_util.py"   # boto3 의존, 쓰지 않음
rm -rf "$TMP"; echo "PartField model code -> $ROOT/src/partfield (commit $COMMIT)"
