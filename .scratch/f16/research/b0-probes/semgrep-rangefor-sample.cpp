struct V { int* begin(); int* end(); };
struct B { V store; V items(); };
B make(int);
void f() {
    for (const int& m : B(1).store.items()) { (void)m; }
    for (int m : make(1).items()) { (void)m; }
    for (int m : B(2).items()) { (void)m; }
}
