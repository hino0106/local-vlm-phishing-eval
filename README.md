# 保存済みWebデータを使ったフィッシング判定の比較

RTX 5090でQwen3.5-4BとQwen3.8-27Bを動かし、正規・フィッシング各350件を評価しました。URL文字列と保存画像、判定の選択肢、思考モードを変えた結果をまとめています。[Qiita記事](article/qiita.md)

- [主評価の集計表](results/runs/zenodo-v2-full/metrics/evaluation/table.md)
- [三択・二択と応答時間の集計表](results/runs/zenodo-v2-full/metrics/article-review/full/table.md)
- [評価方法](docs/methodology.md) · [データセット](docs/datasets.md) · [関連研究](docs/related_work.md)

## 記事の図を再生成する

同梱の集計データで作図できます。PowerShellで、リポジトリのルートから実行してください。Python 3.13と、日本語の図に使えるフォント（MeiryoやNoto Sans CJK JPなど）を用意します。

```powershell
py -3.13 -m venv .venv
$env:PIP_CACHE_DIR = Join-Path (Get-Location) '.cache/pip'
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
& ./.venv/Scripts/python.exe -X utf8 -B -m scripts.plot_qiita_v2
```

作図コードは、`results/runs/zenodo-v2-full/metrics/` 以下の `article-review/full/metrics.json`、`controlled-urls/metrics.json`、`publication-review/statistics.json` を読み、本文の5図を `article/images/` に出力します。出力先を変える場合は `--output-dir` を指定します。[作図コード](scripts/plot_qiita_v2.py)

補足の「三択・思考オフの出力内訳」は、同梱の主評価の集計から再生成できます。

```powershell
@'
from pathlib import Path
from src.common import read_json
from src.figures import publication_outcomes

source = Path("results/runs/zenodo-v2-full/metrics/evaluation/metrics.json")
publication_outcomes(read_json(source), Path("article/images/zenodo-v2-full-outcomes.png"))
'@ | & ./.venv/Scripts/python.exe -X utf8 -B -
```

## 実験を再現する

### 1. 実行環境と公式配布物を用意する

実測環境はWindows 11、64ビット版Python 3.13.1、RTX 5090（32 GB）、PyTorch 2.12.1+cu130、Transformers 5.16.1です。モデルのリビジョンは `src/fetch.py`、シードと画像サイズは `configs/experiment.json` を参照してください。[モデルの取得コード](src/fetch.py) · [実験設定](configs/experiment.json)

図の再生成で作った `.venv` へ、実験用のPyTorchを入れます。次の関数は、以降のコマンドでも使います。作業はリポジトリのルートで行ってください。

```powershell
$env:PIP_CACHE_DIR = Join-Path (Get-Location) '.cache/pip'
$env:HF_HOME = Join-Path (Get-Location) '.cache/hf'
function Invoke-PhishEvaluationPython {
    & ./.venv/Scripts/python.exe -X utf8 -B @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE." }
}
Invoke-PhishEvaluationPython -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
Invoke-PhishEvaluationPython -m pip install -r requirements.txt
Invoke-PhishEvaluationPython -m unittest discover -s tests -v
Invoke-PhishEvaluationPython -m src.fetch 4b
Invoke-PhishEvaluationPython -m src.fetch 27b
```

配布元の `Phishing dataset V2.0.zip` を `data/Phishing dataset V2.0.zip` に置きます。取得から行う場合は `Invoke-PhishEvaluationPython -m src.fetch dataset` も使えます。ZIPは展開せず、サイズとMD5を実行時に照合します。[Zenodoの配布記録](https://zenodo.org/records/23477065)

27Bの主評価はllama.cpp b13406のWindows x64 CUDA 13ビルドを使います。同じリリースのCUDA 13.5 DLLをそろえ、`data/llama-b13406-cuda/llama-server.exe` と同じディレクトリに配置してください。[llama.cpp b13406の配布物](https://github.com/ggml-org/llama.cpp/releases/tag/b13406)

### 2. 先行評価の除外対象と主評価700件を選定する

主評価では、先行試行8件と先行評価70件に含まれた78登録可能ドメインを除いています。これらのマニフェストは、同じ公式ZIPに対する先行評価の選定処理でローカルに再構成できます。コードは公式配布元のZIPから必要な範囲を取得し、ZIPメンバーのCRCを照合します。

```powershell
$PreviousPhishRun = $env:PHISH_RUN_NAME
try {
    $env:PHISH_RUN_NAME = $null
    Invoke-PhishEvaluationPython -m src.fetch_subset --per-class 40
    Invoke-PhishEvaluationPython -m src.prepare --fragments --per-class 40
} finally {
    $env:PHISH_RUN_NAME = $PreviousPhishRun
}
```

準備後、本評価を実行します。再現結果は `zenodo-v2-repro` の名前でローカルに保存します。同梱の集計は `zenodo-v2-full` にあります。

```powershell
./scripts/run.ps1 -Phase evaluation -ArchivePath 'data/Phishing dataset V2.0.zip' `
    -RunName zenodo-v2-repro -ExcludePrevious -Models 4b,27b `
    -GgufBackend cuda -GgufParallel 8 -GgufChunkSize 320
```

このコマンドは試運転各4件と本評価各350件を選定し、URLのみ、画像のみ、URL＋画像、判断基準付きの4条件を評価します。4Bは最大32件のバッチ、27Bは最大8並列です。同じ実行名と設定で再開すると、完了済み予測を再利用します。

### 3. 二択・思考モード・URL構造・確信度の比較を再現する

手順2の700件を使います。二択、記入例のみの変更、思考オンの各条件で推論し、対応付けたURLと確信度の比較を集計します。

```powershell
$PreviousPhishRun = $env:PHISH_RUN_NAME
try {
    $env:PHISH_RUN_NAME = 'zenodo-v2-repro'
    foreach ($UrlVariant in @('binary', 'neutral-example', 'three-thinking', 'binary-thinking')) {
        Invoke-PhishEvaluationPython -m src.infer 27b evaluation --gguf-backend cuda `
            --batch-size 8 --retry-runtime-errors --url-variant $UrlVariant
    }
    Invoke-PhishEvaluationPython -m src.url_followup evaluation

    foreach ($VisionVariant in @('binary', 'binary-thinking')) {
        Invoke-PhishEvaluationPython -m src.infer 27b evaluation --gguf-backend cuda `
            --batch-size 8 --retry-runtime-errors --vision-variant $VisionVariant
    }
    Invoke-PhishEvaluationPython -m src.matched_urls --archive 'data/Phishing dataset V2.0.zip'
    Invoke-PhishEvaluationPython -m src.article_metrics
    Invoke-PhishEvaluationPython -m src.publication_review
} finally {
    $env:PHISH_RUN_NAME = $PreviousPhishRun
}

Invoke-PhishEvaluationPython -m scripts.plot_qiita_v2 `
    --metrics-dir 'results/runs/zenodo-v2-repro/metrics' `
    --output-dir 'results/runs/zenodo-v2-repro/figures/qiita'
```

予測と集計は `results/runs/zenodo-v2-repro/` に出力されます。思考枠、貪欲デコード、JSON採点の詳細は記事の補足に記載しています。実行環境やデバイスの状態により、再実行時の応答時間・VRAM・モデル出力には差が出ることがあります。[詳細な実験条件を載せた記事](article/qiita.md)

### 4. 4Bの出力形式と日本語の偽通販を再現する

4Bの画像のみ・三択で、制約なしとJSON Schema制約ありを比較します。手順2の700枚を使います。元の回答から外側のコードフェンスを外して再採点した結果は、手順3の `src.article_metrics` が集計します。

```powershell
Invoke-PhishEvaluationPython -m pip install pydantic==2.14.4 PyYAML==6.0.5 packaging==26.4
Invoke-PhishEvaluationPython -m pip install --no-deps --only-binary=:all: `
    --target '.cache/schema-libs' lm-format-enforcer==0.11.3 interegular==0.3.3

$PreviousPhishRun = $env:PHISH_RUN_NAME
$PreviousSchemaPythonPath = $env:PYTHONPATH
try {
    $env:PHISH_RUN_NAME = 'zenodo-v2-repro'
    $env:PYTHONPATH = (Resolve-Path '.cache/schema-libs').Path
    foreach ($ImageOutput in @('control', 'schema')) {
        Invoke-PhishEvaluationPython -m src.infer 4b evaluation --batch-size 32 `
            --retry-runtime-errors --image-output $ImageOutput
    }
    Invoke-PhishEvaluationPython -m src.structured_evaluation evaluation
} finally {
    $env:PYTHONPATH = $PreviousSchemaPythonPath
    $env:PHISH_RUN_NAME = $PreviousPhishRun
}
```

日本語の偽通販はScamFerretの別データを使い、正規通販・偽通販各12件を評価します。27Bにはb13406のWindows x64 Vulkan版と同梱DLLを使い、`data/llama-b13406/llama-server.exe` に配置します。[ScamFerretの公開成果物](https://github.com/ScamFerret/artifact) · [偽通販の集計表](results/metrics/shopping/table.md)

```powershell
./scripts/run.ps1 -Phase shopping -RunName scamferret-repro -Models 4b,9b,27b `
    -GgufBackend vulkan -Fetch
```

主評価の画像に対するOCR確認を行う場合は、`PHISH_RUN_NAME` に `zenodo-v2-repro` を指定し、日本語OCRを使えるWindows PowerShell 5.1で `scripts/error-page-audit.ps1` を実行します。その後、同じ実行名で `Invoke-PhishEvaluationPython -m src.evaluate evaluation --gguf-backend cuda` を実行すると、OCRの集計が加わります。[OCR確認コード](scripts/error-page-audit.ps1)

## データの扱い

入力に使うURLは保存データ中の文字列です。対象サイトへの接続やページの実行を行う工程はありません。実URL、元画像、マニフェスト、モデルの生の出力、SQLite、ログ、モデル重みはローカルで管理します。同梱の結果は、条件・クラスごとにまとめた集計値と集計図です。
