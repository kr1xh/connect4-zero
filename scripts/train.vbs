' Runs training with no console window, for a scheduled task:
'   schtasks /Create /TN c4zero-train /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\train.vbs <name> <generations>"
'   schtasks /Run /TN c4zero-train
' A stopped run resumes from its checkpoint when started again. Progress goes to results\<name>.log.
Option Explicit
Dim shell, fso, repo, name, generations
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
name = WScript.Arguments(0)
generations = WScript.Arguments(1)
shell.CurrentDirectory = repo
If Not fso.FolderExists(repo & "\results") Then fso.CreateFolder(repo & "\results")
shell.Run "cmd /c .venv\Scripts\python.exe -m c4zero.train --name " & name & " --generations " & generations & _
    " >> results\" & name & ".log 2>&1", 0, True
