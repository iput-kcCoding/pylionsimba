/* Counts the instructions of one filter cycle on an emulated Cortex-M7 (QEMU, mps2-an500). */
#include <stdint.h>
#include <stdio.h>
#include "ekf.h"
#include "test_data.h"

#define SYST_CSR (*(volatile uint32_t *)0xE000E010)
#define SYST_RVR (*(volatile uint32_t *)0xE000E014)
#define SYST_CVR (*(volatile uint32_t *)0xE000E018)
#define CPACR (*(volatile uint32_t *)0xE000ED88)

extern uint32_t _estack, _sdata, _edata, _sidata, _sbss, _ebss;
extern void initialise_monitor_handles(void);
int main(void);

void Reset_Handler(void) {
  CPACR |= 0xFu << 20; /* switch on the floating-point unit */
  __asm volatile("dsb\n isb");
  for (uint32_t *d = &_sdata, *s = &_sidata; d < &_edata;) *d++ = *s++;
  for (uint32_t *b = &_sbss; b < &_ebss;) *b++ = 0;
  initialise_monitor_handles();
  main();
  for (;;) {
  }
}
static void Fault_Handler(void) {
  puts("FAULT");
  for (;;) {
  }
}
__attribute__((section(".isr_vector"), used)) void (*const vectors[16])(void) = {
    (void (*)(void))&_estack, Reset_Handler, Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler};

static uint32_t ticks(void) { return 0xFFFFFF - SYST_CVR; }
static ekf_t filter = FILTER_INIT;

int main(void) {
  /* With -icount shift=0 every instruction lasts 1 ns; the timer runs at 25 MHz */
  SYST_RVR = 0xFFFFFF;
  SYST_CVR = 0;
  SYST_CSR = 5;
  for (volatile int i = 0; i < 100; ++i) {
  }
  uint32_t total[2] = {0, 0};
  for (int k = 0; k < N_SAMPLES; ++k) {
    uint32_t t0 = ticks();
    ekf_update(&filter, voltage[k], temperature[k], k ? current[k - 1] : 0);
    uint32_t t1 = ticks();
    ekf_predict(&filter, current[k]);
    uint32_t t2 = ticks();
    total[0] += (t1 - t0) & 0xFFFFFF;
    total[1] += (t2 - t1) & 0xFFFFFF;
  }
  printf("soc %.6f update %lu predict %lu\n", (double)ekf_soc(&filter), (unsigned long)(40 * (total[0] / N_SAMPLES)),
         (unsigned long)(40 * (total[1] / N_SAMPLES)));
  extern void _exit(int);
  _exit(0);
}
