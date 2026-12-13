' ============================================================================
' �à®£à ¬¬  ãáâ ­®¢ª¨ Microsoft Works 2.0 ¤«ï MS-DOS (�ãááª ï ¢¥àá¨ï)
' €. ‹¨á¨æª¨å
' bc /o /e /x setup.bas
' link setup.obj
' ============================================================================

DEFINT A-Z
DIM SHARED LastErr AS INTEGER

DECLARE SUB DrawScreen (Title$)
DECLARE SUB DrawBox (R1, C1, R2, C2, Fg, Bg, Shadow)
DECLARE SUB CenterText (Row, Text$, Fg, Bg)
DECLARE SUB VerifyDisk (DiskNum)
DECLARE SUB CopyDisk (DiskNum, Label$, Dest$)
DECLARE SUB UpdateSystem (Dest$)
DECLARE FUNCTION FileExists% (FileName$)

ON ERROR GOTO ErrHandler

Dest$ = "C:\WORKS"
Mode = 1 ' 1 = �®«­ ï (3 ¤¨áª¥âë), 2 = ‘â ­¤ àâ­ ï (2), 3 = Œ¨­¨¬ «ì­ ï (1)

MainMenu:
DrawScreen "“áâ ­®¢ª  Microsoft Works 2.0 ¤«ï MS-DOS"
LOCATE 4, 3: COLOR 15, 1: PRINT "„®¡à® ¯®¦ «®¢ âì ¢ ¯à®£à ¬¬ã ãáâ ­®¢ª¨ Microsoft Works 2.0!"
LOCATE 5, 3: PRINT "�â®â ¬ áâ¥à áª®¯¨àã¥â ä ©«ë ¯à®£à ¬¬ë ­  ¢ è ¦¥áâª¨© ¤¨áª."

DrawBox 7, 3, 18, 78, 15, 1, 0
LOCATE 8, 5: COLOR 14, 1: PRINT "‚ë¡¥à¨â¥ ¢ à¨ ­â ãáâ ­®¢ª¨ (­ ¦¬¨â¥ 1-3, áâà¥«ª¨ ¨«¨ Enter):"

DO
    IF Mode = 1 THEN COLOR 0, 7 ELSE COLOR 15, 1
    LOCATE 10, 5: PRINT " [1] �®«­ ï ãáâ ­®¢ª       (�à®£à ¬¬  + ‘«®¢ à¨ + “à®ª¨)   [3 ¤¨áª¥âë] "
    IF Mode = 2 THEN COLOR 0, 7 ELSE COLOR 15, 1
    LOCATE 11, 5: PRINT " [2] ‘â ­¤ àâ­ ï ãáâ ­®¢ª  (�à®£à ¬¬  + ‘«®¢ à¨/„à ©¢¥àë)  [2 ¤¨áª¥âë] "
    IF Mode = 3 THEN COLOR 0, 7 ELSE COLOR 15, 1
    LOCATE 12, 5: PRINT " [3] Œ¨­¨¬ «ì­ ï ãáâ ­®¢ª  (’®«ìª® ï¤à® ¨ á¯à ¢ª )         [1 ¤¨áª¥â ] "

    COLOR 15, 1
    LOCATE 14, 5: PRINT "Š â «®£ ãáâ ­®¢ª¨: ";
    COLOR 14, 1: PRINT Dest$; SPACE$(45 - LEN(Dest$))
    LOCATE 16, 5: COLOR 7, 1: PRINT "(� ¦¬¨â¥ C çâ®¡ë ¨§¬¥­¨âì ª â «®£, ESC ¤«ï ¢ëå®¤  ¨§ ãáâ ­®¢ª¨)"

    K$ = ""
    WHILE K$ = "": K$ = INKEY$: WEND

    SELECT CASE K$
        CASE "1": Mode = 1
        CASE "2": Mode = 2
        CASE "3": Mode = 3
        CASE CHR$(0) + "H" ' ‘âà¥«ª  ¢¢¥àå
            Mode = Mode - 1: IF Mode < 1 THEN Mode = 3
        CASE CHR$(0) + "P" ' ‘âà¥«ª  ¢­¨§
            Mode = Mode + 1: IF Mode > 3 THEN Mode = 1
        CASE "C", "c", "‘", "á"
            DrawBox 11, 14, 15, 66, 15, 3, 1
            LOCATE 12, 17: COLOR 15, 3: PRINT "‚¢¥¤¨â¥ ¯ãâì ¤«ï ãáâ ­®¢ª¨:"
            LOCATE 13, 17: COLOR 14, 1: PRINT SPACE$(45)
            LOCATE 13, 18: INPUT "", NewDest$
            NewDest$ = UCASE$(LTRIM$(RTRIM$(NewDest$)))
            IF NewDest$ <> "" THEN
                IF RIGHT$(NewDest$, 1) = "\" AND LEN(NewDest$) > 3 THEN
                    NewDest$ = LEFT$(NewDest$, LEN(NewDest$) - 1)
                END IF
                Dest$ = NewDest$
            END IF
            GOTO MainMenu
        CASE CHR$(13) ' Enter
            EXIT DO
        CASE CHR$(27) ' ESC
            GOTO AbortSetup
    END SELECT
LOOP

' ‘®§¤ ­¨¥ æ¥«¥¢®£® ª â «®£ 
MKDIR Dest$

' Š®¯¨à®¢ ­¨¥ „¨áª¥âë 1
CopyDisk 1, "„ˆ‘Š…’“ N1 (�à®£à ¬¬  ¨ ‘¯à ¢ª )", Dest$
SHELL "DEL " + Dest$ + "\SETUP.* >NUL"
SHELL "DEL " + Dest$ + "\DISK1.ID >NUL"

' Š®¯¨à®¢ ­¨¥ „¨áª¥âë 2
IF Mode <= 2 THEN
    CopyDisk 2, "„ˆ‘Š…’“ N2 (‘«®¢ à¨, „à ©¢¥àë ¨ ˜à¨äâë)", Dest$
    SHELL "DEL " + Dest$ + "\DISK2.ID >NUL"
END IF

' Š®¯¨à®¢ ­¨¥ „¨áª¥âë 3
IF Mode = 1 THEN
    CopyDisk 3, "„ˆ‘Š…’“ N3 (ˆ­â¥à ªâ¨¢­ë© á ¬®ãç¨â¥«ì)", Dest$
    SHELL "DEL " + Dest$ + "\DISK3.ID >NUL"
END IF

' ‚®¯à®á ®¡ ®¡­®¢«¥­¨¨ AUTOEXEC.BAT ¨ CONFIG.SYS
DrawScreen "“áâ ­®¢ª  Microsoft Works 2.0 - � áâà®©ª  á¨áâ¥¬ë"
DrawBox 8, 5, 16, 76, 15, 1, 0
LOCATE 10, 8: COLOR 15, 1: PRINT "�¥ª®¬¥­¤ã¥âáï ®¡­®¢¨âì á¨áâ¥¬­ë¥ ä ©«ë:"
LOCATE 11, 10: PRINT "- „®¡ ¢¨âì "; Dest$; " ¢ PATH (ä ©« C:\AUTOEXEC.BAT)"
LOCATE 12, 10: PRINT "- “áâ ­®¢¨âì FILES=20 ¨ BUFFERS=15 (ä ©« C:\CONFIG.SYS)"
LOCATE 14, 8: COLOR 14, 1: PRINT "‚ë¯®«­¨âì  ¢â®¬ â¨ç¥áªãî ­ áâà®©ªã? (Y/N): "

DO
    K$ = UCASE$(INKEY$)
    IF K$ = "Y" OR K$ = "„" THEN
        UpdateSystem Dest$
        EXIT DO
    ELSEIF K$ = "N" OR K$ = "�" OR K$ = CHR$(27) THEN
        EXIT DO
    END IF
LOOP

' ”¨­ «ì­ë© íªà ­
DrawScreen "“áâ ­®¢ª  Microsoft Works 2.0 § ¢¥àè¥­ "
DrawBox 8, 8, 16, 72, 15, 3, 1
CenterText 10, "“áâ ­®¢ª  Microsoft Works 2.0 ãá¯¥è­® § ¢¥àè¥­ !", 15, 3
CenterText 12, "Š â «®£ ¯à®£à ¬¬ë: " + Dest$, 14, 3
CenterText 13, "„«ï § ¯ãáª  àãááª®© ¢¥àá¨¨ ¢¢¥¤¨â¥: RWORKS", 15, 3
CenterText 15, "� ¦¬¨â¥ «î¡ãî ª« ¢¨èã ¤«ï ¢ëå®¤  ¢ MS-DOS...", 7, 3
DO: LOOP WHILE INKEY$ = ""

COLOR 7, 0: CLS
END

AbortSetup:
COLOR 7, 0: CLS
PRINT "“áâ ­®¢ª  Microsoft Works 2.0 ¯à¥à¢ ­  ¯®«ì§®¢ â¥«¥¬."
END

ErrHandler:
LastErr = ERR
RESUME NEXT

' ============================================================================
' �®¤¯à®£à ¬¬ë ¨­â¥àä¥©á , ¯à®¢¥àª¨ ¨ ª®¯¨à®¢ ­¨ï
' ============================================================================

SUB CenterText (Row, Text$, Fg, Bg)
    COLOR Fg, Bg
    Col = 40 - (LEN(Text$) \ 2)
    IF Col < 1 THEN Col = 1
    LOCATE Row, Col: PRINT Text$;
END SUB

SUB CopyDisk (DiskNum, Label$, Dest$)
    IdFile$ = "A:\DISK" + LTRIM$(STR$(DiskNum)) + ".ID"

    DO WHILE NOT FileExists%(IdFile$)
        DrawScreen "“áâ ­®¢ª  Microsoft Works 2.0 ¤«ï MS-DOS"
        DrawBox 9, 6, 15, 74, 15, 4, 1
        CenterText 11, "‚áâ ¢ìâ¥ " + Label$ + " ¢ ¤¨áª®¢®¤ A:", 15, 4
        CenterText 13, "� ¦¬¨â¥ ENTER ¤«ï ¯à®¤®«¦¥­¨ï (¨«¨ ESC ¤«ï ¢ëå®¤ )...", 14, 4
        DO
            K$ = INKEY$
            IF K$ = CHR$(27) THEN COLOR 7, 0: CLS: END
        LOOP UNTIL K$ = CHR$(13)
    LOOP

    VerifyDisk DiskNum

    DrawScreen "“áâ ­®¢ª  Microsoft Works 2.0 ¤«ï MS-DOS"
    DrawBox 9, 6, 16, 74, 15, 1, 0
    CenterText 11, "Š®¯¨à®¢ ­¨¥ ä ©«®¢: " + Label$, 15, 1
    CenterText 12, "–¥«¥¢®© ª â «®£: " + Dest$, 7, 1

    ' Žâà¨á®¢ª  à ¬ª¨ ¯à®£à¥áá-¡ à 
    LOCATE 14, 15: COLOR 15, 1: PRINT "["; SPACE$(48); "]"
    FOR i = 1 TO 16
        LOCATE 14, 15 + i: COLOR 14, 1: PRINT CHR$(219);
        SOUND 32767, .3
    NEXT i

        SHELL "COPY A:\*.* " + Dest$ + "\*.* >NUL"

    FOR i = 17 TO 48
        LOCATE 14, 15 + i: COLOR 14, 1: PRINT CHR$(219);
        SOUND 32767, .2
    NEXT i
END SUB

SUB DrawBox (R1, C1, R2, C2, Fg, Bg, Shadow)
    W = C2 - C1 - 1
    IF Shadow = 1 THEN
        COLOR 8, 0
        FOR r = R1 + 1 TO R2 + 1
            LOCATE r, C1 + 2: PRINT STRING$(C2 - C1 + 1, 176);
        NEXT r
    END IF

    COLOR Fg, Bg
    LOCATE R1, C1: PRINT CHR$(201); STRING$(W, 205); CHR$(187);
    FOR r = R1 + 1 TO R2 - 1
        LOCATE r, C1: PRINT CHR$(186); SPACE$(W); CHR$(186);
    NEXT r
    LOCATE R2, C1: PRINT CHR$(200); STRING$(W, 205); CHR$(188);
END SUB

SUB DrawScreen (Title$)
    COLOR 15, 1
    CLS
    LOCATE 1, 2: PRINT Title$;
    LOCATE 2, 1: PRINT STRING$(80, 205);
    COLOR 0, 7
    LOCATE 25, 1: PRINT LEFT$("  ENTER=�à®¤®«¦¨âì   ‘’�…‹Šˆ/1-3=‚ë¡®à   C=Š â «®£   ESC=‚ëå®¤" + SPACE$(80), 80);
    COLOR 15, 1
END SUB

FUNCTION FileExists% (FileName$)
    LastErr = 0
    f = FREEFILE
    OPEN FileName$ FOR INPUT AS #f
    IF LastErr = 0 THEN
        CLOSE #f
        FileExists% = -1
    ELSE
        FileExists% = 0
    END IF
END FUNCTION

SUB UpdateSystem (Dest$)
    IF FileExists%("C:\AUTOEXEC.BAT") THEN
        SHELL "COPY C:\AUTOEXEC.BAT C:\AUTOEXEC.BAK >NUL"
        f = FREEFILE
        OPEN "C:\AUTOEXEC.BAT" FOR APPEND AS #f
        PRINT #f, ""
        PRINT #f, "SET PATH=%PATH%;" + Dest$
        CLOSE #f
    ELSE
        f = FREEFILE
        OPEN "C:\AUTOEXEC.BAT" FOR OUTPUT AS #f
        PRINT #f, "@ECHO OFF"
        PRINT #f, "SET PATH=" + Dest$
        CLOSE #f
    END IF

    IF FileExists%("C:\CONFIG.SYS") THEN
        SHELL "COPY C:\CONFIG.SYS C:\CONFIG.BAK >NUL"
        f = FREEFILE
        OPEN "C:\CONFIG.SYS" FOR APPEND AS #f
        PRINT #f, ""
        PRINT #f, "FILES=20"
        PRINT #f, "BUFFERS=15"
        CLOSE #f
    ELSE
        f = FREEFILE
        OPEN "C:\CONFIG.SYS" FOR OUTPUT AS #f
        PRINT #f, "FILES=20"
        PRINT #f, "BUFFERS=15"
        CLOSE #f
    END IF
END SUB

SUB VerifyDisk (DiskNum)
    DrawScreen "“áâ ­®¢ª  Microsoft Works 2.0 ¤«ï MS-DOS"
    DrawBox 9, 8, 15, 72, 15, 1, 0
    CenterText 11, "�à®¢¥àª  æ¥«®áâ­®áâ¨ ä ©«®¢ ­  „¨áª¥â¥ N" + LTRIM$(STR$(DiskNum)) + "...", 14, 1
    CenterText 13, "�®¦ «ã©áâ , ¯®¤®¦¤¨â¥...", 7, 1

    SELECT CASE DiskNum
        CASE 1: CheckList$ = "WORKS.EXE|WPS.EXE|WORKS.HLP|WORKS.OVL|HELP.OVL|SPELL.OVL|THESAUR.OVL|RWORKS.COM|SCREEN.VID|INTL.RSC|COMM.SCD|COUNTRY.WPS|FINANCE.WKS|"
        CASE 2: CheckList$ = "THESAUR.LEX|MAIN.DIC|SPELLHLP.ID|THESAUR.ID|TTY.PRD|EPSONFX.PRD|HPDJ.PRD|"
        CASE 3: CheckList$ = "LEARN.EXE|LEARNONE.ID|LEARNTWO.ID|LEARNTHR.ID|WORKSONE.CTX|WORKSONE.SCN|WORKSONE.SOB|WORKSTWO.CTX|WORKSTHR.CTX|"
    END SELECT

    BadFile$ = ""
    PosStart = 1
    DO
        PosEnd = INSTR(PosStart, CheckList$, "|")
        IF PosEnd = 0 THEN EXIT DO
        Item$ = MID$(CheckList$, PosStart, PosEnd - PosStart)
        FullPath$ = "A:\" + Item$

        LastErr = 0
        f = FREEFILE
        OPEN FullPath$ FOR BINARY AS #f
        IF LastErr <> 0 OR LOF(f) = 0 THEN
            BadFile$ = Item$
            IF LastErr = 0 THEN CLOSE #f
            EXIT DO
        END IF

        ' �à®¡­®¥ çâ¥­¨¥ ¯¥à¢®£® ¨ ¯®á«¥¤­¥£® á¥ªâ®à®¢ ä ©«  á ¤¨áª¥âë
        Buf$ = SPACE$(512)
        GET #f, 1, Buf$
        IF LOF(f) > 512 THEN GET #f, LOF(f) - 511, Buf$
        CLOSE #f

        IF LastErr <> 0 THEN
            BadFile$ = Item$
            EXIT DO
        END IF

        PosStart = PosEnd + 1
    LOOP

    IF BadFile$ <> "" THEN
        DrawScreen "Žè¨¡ª  ¯à®¢¥àª¨ ­®á¨â¥«ï - Microsoft Works 2.0"
        DrawBox 8, 8, 16, 72, 15, 4, 1
        CenterText 10, "Ž˜ˆ�Š€: ” ©« " + BadFile$ + " ®âáãâáâ¢ã¥â ¨«¨ ¯®¢à¥¦¤¥­!", 15, 4
        CenterText 12, "�à®¢¥àìâ¥ ¤¨áª¥âã N" + LTRIM$(STR$(DiskNum)) + " ­  ­ «¨ç¨¥ á¡®©­ëå á¥ªâ®à®¢.", 14, 4
        CenterText 14, "� ¦¬¨â¥ ESC ¤«ï ¢ëå®¤  ¨§ ¯à®£à ¬¬ë ãáâ ­®¢ª¨...", 15, 4
        DO: LOOP UNTIL INKEY$ = CHR$(27)
        COLOR 7, 0: CLS
        END
        END IF
END SUB
