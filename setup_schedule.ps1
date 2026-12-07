# One-time setup: creates a Windows scheduled task that runs scheduler.py every 15 minutes.
# scheduler.py only does real work about 2 hours before each FPL deadline.
# Run from the fpl-ai folder:   powershell -ExecutionPolicy Bypass -File setup_schedule.ps1

$project = $PSScriptRoot
$python  = Join-Path $project ".venv\Scripts\pythonw.exe"     # pythonw = no console window

if (-not (Test-Path $python)) { Write-Error "Can't find $python. Run this from the fpl-ai folder."; exit 1 }

$action   = New-ScheduledTaskAction -Execute $python -Argument "scheduler.py" -WorkingDirectory $project
$trigger  = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
              -RepetitionInterval (New-TimeSpan -Minutes 15) -RepetitionDuration (New-TimeSpan -Days 3650)
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable `
              -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
              -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName "FPL AI" -Action $action -Trigger $trigger -Settings $settings `
    -Description "FPL AI pipeline: runs about 2h before each deadline and emails the report" -Force

Write-Host "`nScheduled task 'FPL AI' created. Check it with:  python scheduler.py --status"
