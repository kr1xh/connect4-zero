' Grades saved weights with no console window, for a scheduled task:
'   schtasks /Create /TN c4zero-grade /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\grade.vbs <log> <learning_curve arguments>"
'   schtasks /Run /TN c4zero-grade
' The first argument names the log, results\<log>.log; the rest go to experiments.learning_curve.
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
shell.Run "cmd /c .venv\Scripts\python.exe -m experiments.learning_curve" & args & " >> results\" & WScript.Arguments(0) & ".log 2>&1", 0, True
