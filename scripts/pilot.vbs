' Runs the pilot with no console window, for a scheduled task:
'   schtasks /Create /TN c4zero-pilot /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\pilot.vbs"
'   schtasks /Run /TN c4zero-pilot
' A stopped pilot resumes when started again. Progress goes to results\pilot.log.
Option Explicit
Dim shell, fso, repo
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
shell.CurrentDirectory = repo
If Not fso.FolderExists(repo & "\results") Then fso.CreateFolder(repo & "\results")
shell.Run "cmd /c .venv\Scripts\python.exe -m experiments.pilot >> results\pilot.log 2>&1", 0, True
