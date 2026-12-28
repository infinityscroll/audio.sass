#!/usr/bin/env bash
# Restricted, locally built FlashAttention 2.8.4. NOT a general-purpose FA wheel.
# PY=/path/to/vox/.venv/bin/python WORK=/scratch bash flash.sh
# The venv must already have torch, setuptools, wheel, ninja, packaging, psutil, einops.
# Optional: put the two verified archives beside this script to build offline.
# --prepare-only only verifies sources, applies the pruning and audits launch units.
set -euo pipefail
: "${PY:?set PY to the venv Python}" "${WORK:?set WORK to a writable directory}"
case "${1:-}" in ''|--prepare-only) ;; *) echo 'usage: bash flash.sh [--prepare-only]' >&2; exit 2;; esac
here=$(cd "$(dirname "$0")" && pwd -P)
PY=$(command -v "$PY")
[[ "$PY" = /* ]] || PY="$PWD/$PY"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS TORCH_CUDA_ARCH_LIST
export BUILD_TARGET=cuda FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTENTION_SKIP_CUDA_BUILD=FALSE
export FLASH_ATTENTION_FORCE_CXX11_ABI=FALSE FLASH_ATTENTION_TRITON_AMD_ENABLE=FALSE
export FLASH_ATTN_CUDA_ARCHS=120 FLASH_ATTENTION_DISABLE_DROPOUT=TRUE MAX_JOBS=3 NVCC_THREADS=2
export FLASH_ATTN_LOCAL_VERSION=kv64.sm120.g928cdea0
mkdir -p "$WORK"
root=$(mktemp -d "$(cd "$WORK" && pwd -P)/flash-kv.XXXXXXXX")
echo "FlashAttention restricted build: $root"
cp "$here/$(basename "$0")" "$root/recipe.sh"
cd "$root"
if [[ "${1:-}" != --prepare-only ]]; then
    export PATH="$(dirname "$PY"):$PATH"
    export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}"
    for cmd in uv ninja nm; do command -v "$cmd"; done
    "$CUDA_HOME/bin/nvcc" -V | tee nvcc.txt
    grep -Fq 'V13.2.86' nvcc.txt
    "${CXX:-c++}" --version > cxx.txt
    "$PY" -B - <<'PY' | tee environment.json
import importlib.metadata as md, json, os, platform, sys
from pathlib import Path
p = Path(sys.prefix).resolve()
assert sys.prefix != sys.base_prefix and p.name == '.venv' and (p/'pyvenv.cfg').is_file(), p
if os.environ.get('V'):
    assert p == (Path(os.environ['V'])/'.venv').resolve(), p
assert sys.version_info[:3] == (3,12,3) and sys.platform == 'linux' and platform.machine() == 'x86_64', sys.version
import torch
assert str(torch.__version__) == '2.15.0+cu132' and torch.version.cuda == '13.2', torch.__version__
versions = {n:md.version(n) for n in ('torch','setuptools','wheel','packaging','ninja','psutil','einops')}
from wheel.bdist_wheel import bdist_wheel
print(json.dumps(dict(python=sys.version, packages=versions, torch_abi=torch._C._GLIBCXX_USE_CXX11_ABI,
                       settings={k:os.environ[k] for k in ('FLASH_ATTENTION_FORCE_BUILD','FLASH_ATTENTION_SKIP_CUDA_BUILD',
                           'FLASH_ATTENTION_FORCE_CXX11_ABI','FLASH_ATTENTION_TRITON_AMD_ENABLE','FLASH_ATTN_CUDA_ARCHS',
                           'FLASH_ATTENTION_DISABLE_DROPOUT','FLASH_ATTN_LOCAL_VERSION','MAX_JOBS','NVCC_THREADS','BUILD_TARGET')}), indent=2))
PY
fi
fa=928cdea0aaa96ea99a366109cc64d4207a69b84d
cut=7127592069c2fe01b041e174ba4345ef9b279671
fetch() {
    if [[ -f "$here/$1" ]]; then cp "$here/$1" "$1"; else
        curl -fsSL --retry 3 --connect-timeout 15 "https://codeload.github.com/$2/tar.gz/$3" -o "$1"
    fi
}
fetch fa.tar.gz Dao-AILab/flash-attention "$fa" & fp=$!
fetch cutlass.tar.gz NVIDIA/cutlass "$cut" & cp_id=$!
wait "$fp"; wait "$cp_id"
cat > archives.sha256 <<'HASH'
4a2bf0b3e6295d9bfec8fc8204589d9788116d52ec226eab398ea83e7e7f45c4  fa.tar.gz
12baa9c2bf22eaca065b5e55387c21bb4ac742992a6ecd2dd1d3b016dfd25a0a  cutlass.tar.gz
HASH
sha256sum -c archives.sha256
mkdir src
tar -xzf fa.tar.gz --strip-components=1 -C src
mkdir -p src/csrc/cutlass
tar -xzf cutlass.tar.gz --strip-components=1 -C src/csrc/cutlass "cutlass-$cut/include" "cutlass-$cut/LICENSE.txt"
test -f src/csrc/cutlass/include/cutlass/cutlass.h
cd src
"$PY" -B - "$fa" "$cut" <<'PY'
import ast, difflib, hashlib, json, re, sys
from pathlib import Path
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
frontend = {
 'flash_attn/__init__.py':'b26af89142495543726c13defd4913c43476accd46eb13f99375c96c9eb5e28c',
 'flash_attn/flash_attn_interface.py':'b34bea722e031533e917e527d317f55ba75095657a139c0cf0335520a7b39bb9',
}
for p,d in frontend.items(): assert sha(p)==d, p
api='csrc/flash_attn/flash_api.cpp'
base='csrc/flash_attn/src/'
units=[api, base+'flash_fwd_split_hdim64_bf16_sm80.cu', base+'flash_fwd_split_align_hdim64_bf16_sm80.cu']
orig={p:Path(p).read_text() for p in ['setup.py',api]}
assert sha('setup.py')=='ed127091d74a87d29d7753730c6a3a484b95966115482f1409d36e04f4d44ac7'
assert sha(api)=='b9dae1bc6a202cbcae9762723948e780a288ac9a1d757afc97e12844e7a4d14e'
s=orig['setup.py']
start=s.index('sources=[\n'); end=s.index('],\n            extra_compile_args=',start)+1
assert set(units)<=set(ast.literal_eval(s[start+8:end]))
s=s[:start]+'sources='+repr(units)+s[end:]
flags=['-DFLASHATTENTION_DISABLE_'+x for x in ('BACKWARD','ALIBI','SOFTCAP','UNEVEN_K')]
assert s.count('feature_flags = []')==1 and all(f in s for f in flags)
s=s.replace('feature_flags = []','feature_flags = '+repr(flags))
# Keep upstream -O3, C++20, fast math, 120 gencodes, TORCH ABI and both switch trees.
ast.parse(s)
c=orig[api]
# Remove unexported functions, including run_mha_bwd (which references every bwd template).
# Keep the actual stock forward switches. Only let the applicable branch instantiate.
c=c[:c.index('void set_params_dgrad(')]+c[c.index('void run_mha_fwd('):]
c=c[:c.index('std::vector<at::Tensor>\nmha_fwd(')]+c[c.index('std::vector<at::Tensor>\nmha_fwd_kvcache('):]
i=c.index('                if (params.num_splits <= 1 && !force_split_kernel)')
j=c.index('            });',i)
c=c[:i]+'''                TORCH_CHECK(force_split_kernel && params.is_bf16 && params.d == 64 &&
                            !params.is_causal && params.window_size_left == 749 && params.window_size_right == 0,
                            "Only BF16 d64 paged local splitKV is compiled");
                if constexpr (std::is_same_v<elem_type, cutlass::bfloat16_t> && kHeadDim == 64 && !Is_causal) {
                    run_mha_fwd_splitkv_dispatch<elem_type, kHeadDim, Is_causal>(params, stream);
                } else {
                    TORCH_CHECK(false, "Unsupported FlashAttention specialization");
                }
'''+c[j:]
c='#include <type_traits>\n'+c
# Reject all other native argument combinations before any allocation or launch.
pos=c.index('    bool is_sm8x_min =',c.index('mha_fwd_kvcache('))
c=c[:pos]+'''    TORCH_CHECK(cc_major == 12 && cc_minor == 0, "SM120-only FlashAttention build");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k_ && v_ && block_table_ && seqlens_k_ &&
                !rotary_cos_ && !rotary_sin_ && !cache_batch_idx_ && !leftpad_k_ && !alibi_slopes_ && !out_ &&
                is_rotary_interleaved && softcap == 0.f && softmax_scale == 0.125f && is_causal &&
                window_size_left == 749 && window_size_right == 0 &&
                (num_splits == 0 || num_splits == 1 || num_splits == 4),
                "Restricted FlashAttention: BF16 paged append, causal (749,0), scale 1/8, splits 0/1/4 only");
    CHECK_SHAPE(q, 1, 4, 32, 64);
    CHECK_SHAPE(k_.value(), 1, 4, 32, 64);
    CHECK_SHAPE(v_.value(), 1, 4, 32, 64);
    CHECK_SHAPE(kcache, 4, 256, 32, 64);
    CHECK_SHAPE(vcache, 4, 256, 32, 64);
    CHECK_SHAPE(block_table_.value(), 1, 4);
    CHECK_SHAPE(seqlens_k_.value(), 1);
    TORCH_CHECK(q.is_contiguous() && k_->is_contiguous() && v_->is_contiguous() &&
                kcache.is_contiguous() && vcache.is_contiguous() && block_table_->is_contiguous() &&
                q.device() == k_->device() && q.device() == v_->device() && q.device() == kcache.device() &&
                q.device() == vcache.device() && q.device() == block_table_->device() && q.device() == seqlens_k_->device(),
                "Contiguous same-device tensors required");
'''+c[pos:]
c=c[:c.index('    m.doc() =')]+'''    m.doc() = "Restricted FlashAttention: SM120 BF16 paged local fwd_kvcache only";
'''+c[c.index('    m.def("fwd_kvcache"'):]
assert c.count('m.def(')==1 and 'run_mha_bwd' not in c and 'run_mha_fwd_<' not in c
assert 'params.is_causal = window_size_left < 0 && window_size_right == 0;' in c
assert 'force_split_kernel=*/k_.has_value() || cache_batch_idx_.has_value() || paged_KV' in c
assert 'seqlens_k.max().item<int>()' in c and 'currentStreamCaptureStatusMayInitCtx' in c
assert 'num_splits_heuristic(' in c and 'run_mha_fwd_splitkv_dispatch<elem_type, kHeadDim, Is_causal>' in c
spl,align=[Path(x).read_text() for x in units[1:]]
sig='run_mha_fwd_splitkv_align<cutlass::bfloat16_t, 64, false>'
assert 'extern template void '+sig in spl and 'template void '+sig in align
assert 'template void run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, 64, false>' in spl
launch=Path(base+'flash_fwd_launch_template.h').read_text()
assert all(x in launch for x in ['if (params.num_splits == 1)', 'run_mha_fwd_splitkv_align<T, Headdim, Is_causal>',
            'LOCAL_SWITCH(', 'BOOL_SWITCH(params.knew_ptr != nullptr, Append_KV', 'flash_fwd_splitkv_combine_kernel'])
patch=[]
for p,t in [('setup.py',s),(api,c)]:
    patch.extend(difflib.unified_diff(orig[p].splitlines(True),t.splitlines(True),'a/'+p,'b/'+p))
    Path(p).write_text(t)
Path('../restriction.patch').write_text(''.join(patch))
record=dict(flash_attention=sys.argv[1],cutlass_gitlink=sys.argv[2], frontend=frontend, units=units,
            restricted_to='SM120 BF16 contiguous B1 Q4 H32 D64 paged KV append 4x256 causal (749,0) scale .125 splits 0/1/4',
            files={p:sha(p) for p in [*units,'setup.py','../restriction.patch','../recipe.sh',*sorted(str(f) for f in Path(base).glob('*.h'))]})
Path('../sources.json').write_text(json.dumps(record,indent=2)+'\n')
print('Verified unchanged frontends, dispatch + aligned instantiation, auto heuristic and capture guard:', *units)
PY
cd "$root"
if [[ "${1:-}" == --prepare-only ]]; then echo 'Preparation only; no compilation or install.'; exit 0; fi
(cd src && "$PY" -B setup.py bdist_wheel --dist-dir "$root/wheel") 2>&1 | tee build.log
cp src/build/temp.*/build.ninja .
wheels=(wheel/*.whl); test "${#wheels[@]}" = 1; test -f "${wheels[0]}"
sha256sum "${wheels[0]}" > wheel.sha256
ext=(src/build/lib.*/flash_attn_2_cuda*.so); test "${#ext[@]}" = 1
nm -C "${ext[0]}" > symbols.txt
if grep -E ' U .*flash::run_mha_' symbols.txt; then echo 'Unresolved launch symbol' >&2; exit 1; fi
grep -F 'flash::run_mha_fwd_splitkv_dispatch<' symbols.txt
grep -F 'flash::run_mha_fwd_splitkv_align<' symbols.txt
uv pip install --python "$PY" --no-index --no-deps --reinstall-package flash-attn "${wheels[0]}"
"$PY" -B - <<'PY' | tee installed.json
from pathlib import Path
import hashlib, importlib.metadata as md, importlib.util, json, os, sys
import torch, flash_attn as fa, flash_attn.flash_attn_interface as fi, flash_attn_2_cuda as native
d=md.distribution('flash-attn')
assert d.version=='2.8.4+'+os.environ['FLASH_ATTN_LOCAL_VERSION'] and fa.__version__=='2.8.4'
assert fi.flash_attn_gpu is native and fa.flash_attn_with_kvcache is fi.flash_attn_with_kvcache
assert callable(native.fwd_kvcache) and not any(hasattr(native,x) for x in ('bwd','varlen_bwd','fwd','varlen_fwd'))
expected=json.loads(Path('sources.json').read_text())['frontend']
files={str(p):d.locate_file(p).resolve() for p in d.files or ()}
hashes={}
for mod,rel in ((fa,'flash_attn/__init__.py'),(fi,'flash_attn/flash_attn_interface.py'),(native,Path(native.__file__).name)):
    p=files[rel]; assert p==Path(mod.__file__).resolve() and p.is_relative_to(Path(sys.prefix).resolve()), p
    hashes[rel]=hashlib.sha256(p.read_bytes()).hexdigest()
    if rel in expected: assert hashes[rel]==expected[rel], rel
if importlib.util.find_spec('audio_sass') is not None:
    from audio_sass.controls import _require
    _require('flash-attn','2.8.4')
Path('METADATA').write_text(d.read_text('METADATA'))
Path('RECORD').write_text(d.read_text('RECORD'))
print(json.dumps(dict(distribution=d.version,sha256=hashes,scope=native.__doc__),indent=2))
PY
echo "Installed restricted FlashAttention. Evidence: $root; elapsed: ${SECONDS}s. No GPU correctness or performance test performed."
