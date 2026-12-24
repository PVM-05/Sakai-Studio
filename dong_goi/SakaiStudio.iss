; Dựng bằng: iscc /DPhienBan=3.18.0 dong_goi\SakaiStudio.iss
#ifndef PhienBan
  #define PhienBan "0.0.0"
#endif

[Setup]
AppId={{7C1E3C55-6E0B-4B0A-9C0A-5A6B1D3F2E90}
AppName=Sakai Studio
AppVersion={#PhienBan}
AppPublisher=Sakai Studio
; Cài theo từng người dùng vì ứng dụng ghi trọng số và thiết lập vào thư mục cài đặt.
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\Sakai Studio
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist\bo_cai
OutputBaseFilename=SakaiStudio-{#PhienBan}
SetupIconFile=..\design\vsr.ico
UninstallDisplayIcon={app}\SakaiStudio.exe
Compression=lzma2/fast
LZMANumBlockThreads=4
SolidCompression=no
; GitHub giới hạn mỗi tệp phát hành dưới 2 GiB.
DiskSpanning=yes
DiskSliceSize=1900000000
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Tạo biểu tượng trên màn hình"

[Files]
Source: "..\dist\SakaiStudio\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Sakai Studio"; Filename: "{app}\SakaiStudio.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Sakai Studio"; Filename: "{app}\SakaiStudio.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\SakaiStudio.exe"; Description: "Mở Sakai Studio"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent
