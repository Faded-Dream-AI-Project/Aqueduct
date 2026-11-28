// main.c — aqueduct entry point.
#define _GNU_SOURCE
#include "aq_core.h"
int aq_cli_main(int argc, char **argv);
int main(int argc, char **argv) { return aq_cli_main(argc, argv); }
