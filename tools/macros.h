#include <stdlib.h>

/* Guard each macro, not the file: a push/undef scope may need to include it
 * again. Reaching the builtin is undefined behavior, so abort in debug builds. */
#if !defined(TH10_UNREACHABLE) && defined(NDEBUG) && defined(__has_builtin)
    #if __has_builtin(__builtin_unreachable)
        #define TH10_UNREACHABLE() __builtin_unreachable()
    #endif
#endif
#ifndef TH10_UNREACHABLE
    #define TH10_UNREACHABLE() abort()
#endif
