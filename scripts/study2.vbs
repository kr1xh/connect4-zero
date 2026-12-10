' Runs Study 2's grading with no console window, for a scheduled task:
'   schtasks /Create /TN c4zero-study2 /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\study2.vbs <log> <study2 arguments>"
'   schtasks /Run /TN c4zero-study2
' The first argument names the log, results\<log>.log; the rest go to experiments.study2.
Option Explicit
Dim shell, fso, repo, args, i
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
shell.CurrentDirectory = repo
If Not fso.FolderExists(repo & "\results") Then fso.CreateFolder(repo & "\results")
args = ""
For i = 1 To WScript.Arguments.Count - 1
    args = args & " " & WScript.Arguments(i)
Next
shell.Run "cmd /c .venv\Scripts\python.exe -m experiments.study2" & args & " >> results\" & WScript.Arguments(0) & ".log 2>&1", 0, True
