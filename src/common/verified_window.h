#ifndef AUTO_TH_VERIFIED_WINDOW_H
#define AUTO_TH_VERIFIED_WINDOW_H

#include <stdbool.h>
#include <wchar.h>
#include <windows.h>
#include <wincrypt.h>

/* A successful search transfers one read-only process handle to the caller. */
typedef struct {
    const WCHAR *name;
    const BYTE *digest;
    HANDLE process;
    HWND window;
} window_search;

static bool matches_image(const WCHAR *path, const BYTE expected[32]) {
    HANDLE file =
        CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    HCRYPTPROV provider = 0;
    HCRYPTHASH hash = 0;
    BYTE buffer[16384];
    BYTE digest[32];
    DWORD size = sizeof(digest);
    DWORD count;
    bool matches = false;

    if (file == INVALID_HANDLE_VALUE) {
        return false;
    }
    if (!CryptAcquireContextW(&provider, NULL, NULL, PROV_RSA_AES, CRYPT_VERIFYCONTEXT) ||
        !CryptCreateHash(provider, CALG_SHA_256, 0, 0, &hash)) {
        goto done;
    }
    while (ReadFile(file, buffer, sizeof(buffer), &count, NULL)) {
        if (count == 0) {
            matches = CryptGetHashParam(hash, HP_HASHVAL, digest, &size, 0) && size == sizeof(digest) &&
                      memcmp(digest, expected, size) == 0;
            break;
        }
        if (!CryptHashData(hash, buffer, count, 0)) {
            break;
        }
    }
done:
    if (hash != 0) {
        CryptDestroyHash(hash);
    }
    if (provider != 0) {
        CryptReleaseContext(provider, 0);
    }
    CloseHandle(file);
    return matches;
}

static bool owns_window(HANDLE process, HWND window) {
    DWORD pid = 0;
    return GetWindowThreadProcessId(window, &pid) != 0 && pid == GetProcessId(process) &&
           WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
}

static BOOL CALLBACK find_window(HWND window, LPARAM data) {
    window_search *self = (window_search *)data;
    WCHAR path[32768];
    DWORD length = ARRAYSIZE(path);
    DWORD pid = 0;
    HANDLE process;

    if (!IsWindowVisible(window) || GetWindow(window, GW_OWNER) != NULL || !GetWindowThreadProcessId(window, &pid)) {
        return TRUE;
    }
    process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid);
    if (process == NULL) {
        return TRUE;
    }
    if (QueryFullProcessImageNameW(process, 0, path, &length)) {
        const WCHAR *name = wcsrchr(path, L'\\');
        if (name != NULL && _wcsicmp(name + 1, self->name) == 0 && matches_image(path, self->digest) &&
            owns_window(process, window)) {
            /* Keep the verified process alive for the identity check when adding read access. */
            HANDLE reader = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ | SYNCHRONIZE, FALSE, pid);
            if (reader != NULL && owns_window(process, window)) {
                self->process = reader;
                reader = NULL;
                self->window = window;
            }
            if (reader != NULL) {
                CloseHandle(reader);
            }
        }
    }
    CloseHandle(process);
    return self->process == NULL;
}

#endif
