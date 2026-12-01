' Labels the benchmark with no console window, band by band, for a scheduled task:
'   schtasks /Create /TN c4zero-label-bench /SC ONCE /ST 00:00 /TR "wscript.exe <repo>\scripts\label-bench.vbs"
'   schtasks /Run /TN c4zero-label-bench
' Each band resumes from the rows already in bench/positions.tsv. Progress goes to results/label-bench.log.
Option Explicit
Dim shell, fso, repo, bands, i
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
repo = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
shell.CurrentDirectory = repo
If Not fso.FolderExists(repo & "\results") Then fso.CreateFolder(repo & "\results")

' Band and row count, cheapest band first so a stopped run still leaves the late bands complete.
' 4-9 is capped at 500: about 19 s per row on 3 workers, so 1,000 rows would take over 5 hours.
bands = Array("30+", 1000, "20-29", 1000, "10-19", 1000, "4-9", 500)
For i = 0 To UBound(bands) Step 2
    shell.Run "cmd /c .venv\Scripts\python.exe -m c4zero.bench label --band " & bands(i) & _
              " --n " & bands(i + 1) & " --workers 3 >> results\label-bench.log 2>&1", 0, True
Next
