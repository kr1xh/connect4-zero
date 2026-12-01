' Runs the baselines study with no console window, for a scheduled task:
'   schtasks /Create /TN c4zero-baselines /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\baselines.vbs"
'   schtasks /Run /TN c4zero-baselines
' Agents with a saved result are skipped, so a stopped run resumes. Progress goes to results\baselines.log.
Option Explicit
Dim shell, fso, repo
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
shell.CurrentDirectory = repo
If Not fso.FolderExists(repo & "\results") Then fso.CreateFolder(repo & "\results")
shell.Run "cmd /c .venv\Scripts\python.exe -m experiments.baselines >> results\baselines.log 2>&1", 0, True
