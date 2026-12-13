; SPDX-License-Identifier: GPL-3.0-or-later
; Inno Setup script of the Windows installer (docs/decisions/0033). It wraps the
; PyInstaller folder dist\OpenPitch made by packaging\build.py:
;
;   iscc /DAppVersion=0.1.0 packaging\windows\openpitch.iss
;
; Per-user install (no administrator rights), a Start menu entry, an uninstaller.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\OpenPitch"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
; Keep this AppId: Windows uses it to find an earlier install to update.
AppId={{0EE10D1E-D089-41D9-A651-91311C9ECFA3}
AppName=OpenPitch
AppVersion={#AppVersion}
AppVerName=OpenPitch {#AppVersion}
AppPublisher=OpenPitch
AppPublisherURL=https://github.com/thierryreding/openpitch
AppSupportURL=https://github.com/thierryreding/openpitch/issues
DefaultDirName={autopf}\OpenPitch
DefaultGroupName=OpenPitch
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile={#SourceDir}\LICENSE.txt
OutputDir={#OutputDir}
OutputBaseFilename=OpenPitch-{#AppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\OpenPitch Studio.exe
UninstallDisplayName=OpenPitch {#AppVersion}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; An update replaces the program folder: no libraries of an older version stay behind.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\OpenPitch Studio"; Filename: "{app}\OpenPitch Studio.exe"
Name: "{group}\OpenPitch command prompt"; Filename: "{cmd}"; Parameters: "/k set ""PATH={app};%PATH%"" && openpitch --help"; WorkingDir: "{userdocs}"
Name: "{group}\Licences"; Filename: "{app}\licenses\README.txt"
Name: "{group}\{cm:UninstallProgram,OpenPitch}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\OpenPitch Studio"; Filename: "{app}\OpenPitch Studio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\OpenPitch Studio.exe"; Description: "{cm:LaunchProgram,OpenPitch Studio}"; Flags: nowait postinstall skipifsilent
