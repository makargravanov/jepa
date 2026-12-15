@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "launcher=%~dp0..\codex-fork\codex-local.cmd"
set "person=astra"
set "options=-m gpt-6.3-astra"
if /i "%~1"=="sol" (
    set "launcher=%~dp0..\codex-fork\codex-keyruo.cmd"
    set "person=sol"
    set "options=-m gpt-6.1-sol -c model_reasoning_effort=ultra -c agents.default_subagent_reasoning_effort=ultra -c service_tier=fast"
) else if /i not "%~1"=="astra" if /i not "%~1"=="--version" if not "%~1"=="" goto usage
if not exist "%launcher%" (
    echo Cannot find "%launcher%" 1>&2
    exit /b 1
)
if /i "%~1"=="--version" goto version
if /i "%~2"=="--version" goto version
set "workers=4"
if not "%~2"=="" (
    set "workers="
    for /l %%n in (1,1,99) do if "%~2"=="%%n" set "workers=%%n"
)
if not defined workers goto usage
call "%launcher%" %options% -c agents.enabled=true -c agents.max_concurrent_threads_per_session=%workers% "As coordinator %person%, read AGENTS.md and coordination/PROTOCOL.md. Take one open task from the board. Coordinate native Codex subagents with up to %workers% slots as useful. Use local CPU and check the result. Report in Russian."
exit /b %errorlevel%
:version
call "%launcher%" %options% --version
exit /b %errorlevel%
:usage
echo Usage: research.cmd [astra^|sol] [1..99^|--version] 1>&2
exit /b 2
