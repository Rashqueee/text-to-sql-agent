param(
    [string]$User = "postgres",
    [string]$Database = "BIRD"
)

$dump = Join-Path (Split-Path -Parent $PSScriptRoot) "data/raw/MINIDEV_postgresql/BIRD_dev.sql"
psql -U $User -d $Database -f $dump
exit $LASTEXITCODE
