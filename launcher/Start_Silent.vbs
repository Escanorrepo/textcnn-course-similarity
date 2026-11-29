Option Explicit
' Silent launcher: starts the Django server without a console window,
' then opens the browser. Errors are shown as message boxes.

Dim fso, sh, root, py, port, q, o, all, lines, ln, occupied, pid

Set fso = CreateObject("Scripting.FileSystemObject")
Set sh  = CreateObject("WScript.Shell")

port = "8000"
q = Chr(34)

' project root = parent of this launcher folder
root = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
py = root & "\.venv\Scripts\python.exe"

If Not fso.FileExists(py) Then
    MsgBox "Virtual environment not found:" & vbCrLf & py & vbCrLf & vbCrLf & _
           "Please create it first: python -m venv .venv", 16, "TxtCNN"
    WScript.Quit 1
End If

' ---- check whether port 8000 is occupied ----
occupied = False
Set o = sh.Exec("cmd /c netstat -ano")
all = o.StdOut.ReadAll()
lines = Split(all, vbCrLf)
For Each ln In lines
    If InStr(ln, ":" & port & " ") > 0 And InStr(ln, "LISTENING") > 0 Then
        occupied = True
    End If
Next

If occupied Then
    If MsgBox("Port " & port & " is already in use (usually an old TxtCNN instance)." & vbCrLf & _
              "Kill it and continue?", 4 + 48, "TxtCNN") <> 6 Then
        WScript.Quit 0
    End If
    sh.Run q & root & "\launcher\Stop_TxtCNN.bat" & q & " /q", 0, True
    WScript.Sleep 1500
End If

' ---- apply migrations silently (safe to repeat) ----
sh.CurrentDirectory = root
sh.Run q & py & q & " manage.py migrate --noinput", 0, True

' ---- start server hidden and open the browser ----
sh.Run q & py & q & " manage.py runserver 127.0.0.1:" & port, 0, False
WScript.Sleep 4000
sh.Run "http://127.0.0.1:" & port, 1, False

WScript.Quit 0
