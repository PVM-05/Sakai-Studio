# coding: utf-8
import re
import os
import sys
import requests

from PySide6.QtCore import QVersionNumber

from src.core.config import VERSION, PROJECT_UPDATE_URLS, tr


class VersionService:
    """ Version service """

    def __init__(self):
        self.current_version = VERSION
        self.lastest_version = VERSION
        self.version_pattern = re.compile(r'v*((\d+)\.(\d+)\.(\d+))')
        self.api_endpoints = PROJECT_UPDATE_URLS

    def get_latest_version(self):
        """ get latest version """
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/112.0.0.0 Safari/537.36 Edg/112.0.1722.64"
        }

        proxy = self.get_system_proxy()
        proxies = {
            "http": proxy,
            "https": proxy
        }

        # EN: Try each API address in turn
        # VI: Thử lần lượt từng địa chỉ API
        for url in self.api_endpoints:
            try:
                response = requests.get(url, headers=headers, timeout=5, allow_redirects=True, proxies=proxies)
                response.raise_for_status()
                
                version = response.json()['tag_name']  # type:str
                match = self.version_pattern.search(version)
                if not match:
                    continue

                self.lastest_version = match.group(1)
                print(tr['VersionService']['VersionInfo'].format(VERSION, self.lastest_version))
                return self.lastest_version
            except Exception as e:
                # Nếu là lỗi 404 (Not Found) hoặc lỗi máy chủ/proxy (500, 502) do kho repo chưa có Releases nào
                is_release_not_found = False
                if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
                    if e.response.status_code in [404, 500, 502]:
                        is_release_not_found = True
                
                # Chỉ in lỗi ra console nếu không phải lỗi chưa tạo release
                if not is_release_not_found:
                    print(tr['VersionService']['RequestError'].format(url, str(e)))
                continue
        
        # EN: Return the current version when every address fails
        # VI: Trả về phiên bản hiện tại nếu mọi địa chỉ đều lỗi
        return VERSION

    def has_new_version(self) -> bool:
        """ check whether there is a new version """
        version = QVersionNumber.fromString(self.get_latest_version())
        current_version = QVersionNumber.fromString(self.current_version)
        return version > current_version

    def get_system_proxy(self):
        """ get system proxy """
        if sys.platform == "win32":
            try:
                import winreg

                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Microsoft\Windows\CurrentVersion\Internet Settings') as key:
                    enabled, _ = winreg.QueryValueEx(key, 'ProxyEnable')

                    if enabled:
                        proxy_val, _ = winreg.QueryValueEx(key, 'ProxyServer')
                        proxy_str = str(proxy_val or "").strip()
                        if proxy_str:
                            return proxy_str if "://" in proxy_str else "http://" + proxy_str
            except:
                pass
        elif sys.platform == "darwin":
            s = os.popen('scutil --proxy').read()
            info = dict(re.findall(r'(?m)^\s+([A-Z]\w+)\s+:\s+(\S+)', s))

            if info.get('HTTPEnable') == '1':
                return f"http://{info['HTTPProxy']}:{info['HTTPPort']}"
            elif info.get('ProxyAutoConfigEnable') == '1':
                return info['ProxyAutoConfigURLString']

        return os.environ.get("http_proxy")