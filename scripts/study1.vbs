' Runs Study 1's main run with no console window, for a scheduled task:
'   schtasks /Create /TN c4zero-main /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\study1.vbs <name> <minutes>"
'   schtasks /Run /TN c4zero-main
' Trains for <minutes> of self-play and training, then grades the saved weights. Started again with the
' same name it resumes. Progress goes to results\<name>.log; the last line is "study1 finished".
Option Explicit
Dim shell, fso, repo, name
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
name = WScript.Arguments(0)
shell.CurrentDirectory = repo
If Not fso.FolderExists(repo & "\results") Then fso.CreateFolder(repo & "\results")
shell.Run "cmd /c .venv\Scripts\python.exe -m experiments.study1 --name " & name & " --minutes " & WScript.Arguments(1) & _
    " >> results\" & name & ".log 2>&1", 0, True
