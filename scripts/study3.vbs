' Runs Study 3 with no console window, for a scheduled task:
'   schtasks /Create /TN c4zero-study3 /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\study3.vbs <minutes> [workers]"
'   schtasks /Run /TN c4zero-study3
' Trains the eight nets for <minutes> of self-play and training each and grades them. Started again it skips
' the finished runs and resumes the others. Progress goes to results\study3.log; the last line is "study3 finished".
Option Explicit
Dim shell, fso, repo, workers
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
shell.CurrentDirectory = repo
workers = ""
If WScript.Arguments.Count > 1 Then workers = " --workers " & WScript.Arguments(1)
If Not fso.FolderExists(repo & "\results") Then fso.CreateFolder(repo & "\results")
shell.Run "cmd /c .venv\Scripts\python.exe -m experiments.study3 --minutes " & WScript.Arguments(0) & workers & _
    " >> results\study3.log 2>&1", 0, True
