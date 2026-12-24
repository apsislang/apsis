/* Compile as LP64 XPLINK and bind the resulting APSDRV64 with APSXP64. */
#include "APSXP64.h"

int main(void) {
    APSXP64_area area = APSXP64_INIT;
    area.args[0] = 50000;
    area.args[1] = 12500;
    area.args[2] = 50;
    int rc = APSXP64(&area);
    if (rc) return rc;
    if (area.result != 37450) return 8;
    area.version = 2;
    return APSXP64(&area) == 12 ? 0 : 16;
}
