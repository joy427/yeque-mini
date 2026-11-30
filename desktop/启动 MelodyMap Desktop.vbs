Set shell = CreateObject("WScript.Shell")
shell.Run """" & Left(WScript.ScriptFullName, Len(WScript.ScriptFullName) - 4) & ".cmd" & """", 0, False
