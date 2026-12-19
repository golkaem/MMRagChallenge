# Использование: .\run_all.ps1            (полный прогон)
#                .\run_all.ps1 -SkipBaseline   (только решение)
param([switch]$SkipBaseline)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force runs | Out-Null

function Run($log, $cmd) {
    $exe = $cmd[0]; $rest = $cmd[1..($cmd.Length - 1)]
    & $exe @rest | Tee-Object $log
    if ($LASTEXITCODE -ne 0) { throw "Ошибка: $($cmd -join ' ')" }
}

if (-not $SkipBaseline) {
    Run runs\base_index.log       @("python","baseline.py","index")
    Run runs\base_search_dev.log  @("python","baseline.py","search","--split","dev")
    Run runs\base_search_test.log @("python","baseline.py","search","--split","test")
    Run runs\base_eval.json       @("python","evaluate.py","runs/dev.jsonl")
}

Run runs\hybrid_index.log @("python","solution.py","index","--batch-size","2")

$configs = [ordered]@{
    dense  = @("--bm25-weight","0","--dense-weight","1","--no-structure")
    bm25   = @("--bm25-weight","1","--dense-weight","0","--no-structure")
    hybrid = @("--no-structure")
    final  = @()
}
foreach ($name in $configs.Keys) {
    foreach ($split in "dev","test") {
        $cmd = @("python","solution.py","search","--split",$split,
                 "--output","runs/${name}_${split}.jsonl") + $configs[$name]
        Run "runs\${name}_${split}.log" $cmd
    }
    Run "runs\${name}_eval.json" @("python","evaluate.py","runs/${name}_dev.jsonl")
}

# Проверка формата test
python evaluate.py runs/final_test.jsonl --questions data/test.jsonl
