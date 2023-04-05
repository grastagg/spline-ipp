#!/bin/sh

if [ -n "$DESTDIR" ] ; then
    case $DESTDIR in
        /*) # ok
            ;;
        *)
            /bin/echo "DESTDIR argument must be absolute... "
            /bin/echo "otherwise python's distutils will bork things."
            exit 1
    esac
fi

echo_and_run() { echo "+ $@" ; "$@" ; }

echo_and_run cd "/home/wderekb/March2023/spline-ipp/src/spline-ipp"

# ensure that Python install destination exists
echo_and_run mkdir -p "$DESTDIR/home/wderekb/March2023/spline-ipp/install/lib/python3/dist-packages"

# Note that PYTHONPATH is pulled from the environment to support installing
# into one location when some dependencies were installed in another
# location, #123.
echo_and_run /usr/bin/env \
    PYTHONPATH="/home/wderekb/March2023/spline-ipp/install/lib/python3/dist-packages:/home/wderekb/March2023/spline-ipp/build/lib/python3/dist-packages:$PYTHONPATH" \
    CATKIN_BINARY_DIR="/home/wderekb/March2023/spline-ipp/build" \
    "/usr/bin/python3" \
    "/home/wderekb/March2023/spline-ipp/src/spline-ipp/setup.py" \
    egg_info --egg-base /home/wderekb/March2023/spline-ipp/build/spline-ipp \
    build --build-base "/home/wderekb/March2023/spline-ipp/build/spline-ipp" \
    install \
    --root="${DESTDIR-/}" \
    --install-layout=deb --prefix="/home/wderekb/March2023/spline-ipp/install" --install-scripts="/home/wderekb/March2023/spline-ipp/install/bin"
