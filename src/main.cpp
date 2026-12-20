#include "bitboard.h"
#include "magic.h"
#include "zobrist.h"
#include "tt.h"
#include "book.h"
#include "uci.h"
#include <iostream>

int main(int argc, char* argv[]) {
    Bitboards::init();
    Magic::init();
    Zobrist::init();

    UCI::loop(argc > 0 && argv[0] ? argv[0] : "rista", argc, argv);

    return 0;
}
