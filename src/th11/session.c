#include "internal.h"
#include <stdlib.h>
#include <wchar.h>
#include <wincrypt.h>

static const BYTE TH11_SHA256[] = {
    0x29, 0x78, 0xB1, 0x7F, 0x61, 0x84, 0xD1, 0x00, 0xD2, 0x49, 0xD4, 0x31, 0x13, 0x48, 0xDD, 0x30,
    0xC5, 0xC3, 0x2E, 0xC7, 0x5C, 0x01, 0x4B, 0x66, 0x7A, 0x52, 0x5B, 0x79, 0x7D, 0x3D, 0x88, 0x13,
};

static bool matches_image(const WCHAR *path) {
    HANDLE file =
        CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    HCRYPTPROV provider = 0;
    HCRYPTHASH hash = 0;
    BYTE buffer[16384];
    BYTE digest[sizeof(TH11_SHA256)];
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
                      memcmp(digest, TH11_SHA256, size) == 0;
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

bool th11_owns_window(HANDLE process, HWND window) {
    DWORD pid = 0;
    return GetWindowThreadProcessId(window, &pid) != 0 && pid == GetProcessId(process) &&
           WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
}

static BOOL CALLBACK find_window(HWND window, LPARAM data) {
    th11_session *self = (th11_session *)data;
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
        if (name != NULL && _wcsicmp(name + 1, L"th11.exe") == 0 && matches_image(path) &&
            th11_owns_window(process, window)) {
            /* Keep the verified process alive for the identity check when adding read access. */
            HANDLE reader = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ | SYNCHRONIZE, FALSE, pid);
            if (reader != NULL && th11_owns_window(process, window)) {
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

th11_result th11_open(th11_session **out) {
    th11_session *session;
    if (!out)
        return (th11_result){.tag = TH11_INVALID_ARGUMENT};
    *out = NULL;
    session = calloc(1, sizeof(*session));
    if (!session)
        return (th11_result){.tag = TH11_NO_MEMORY};
    if (!EnumWindows(find_window, (LPARAM)session) && !session->process) {
        DWORD error = GetLastError();
        free(session);
        return (th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = error};
    }
    if (!session->process) {
        free(session);
        return (th11_result){.tag = TH11_NOT_FOUND};
    }
    *out = session;
    session = NULL;
    return (th11_result){.tag = TH11_OK};
}

/* The named mutex admits only one owner, so only one session can ever
 * transfer a failed lease here. No further attaches can succeed until the
 * runtime unloads. atexit has no user-data slot. */
static HANDLE quarantined_lease;

static void release_quarantine(void) {
    CloseHandle(quarantined_lease);
}

void th11_close(th11_session *session) {
    if (!session)
        return;
    if (th11_stop(session).tag == TH11_DETACH_FAILED) {
        quarantined_lease = session->lease;
        session->lease = NULL;
        /* If registration fails, let Windows reclaim it at process exit. */
        atexit(release_quarantine);
    }
    CloseHandle(session->process);
    free(session);
}

bool th11_read_memory(const th11_session *session, uintptr_t address, void *out, size_t size, th11_result *failure) {
    if (!ReadProcessMemory(session->process, (const void *)address, out, size, NULL)) {
        DWORD error = GetLastError();
        if (failure)
            *failure = (th11_result){.tag = TH11_WIN32_ERROR, .value.win32_error = error};
        return false;
    }
    return true;
}
