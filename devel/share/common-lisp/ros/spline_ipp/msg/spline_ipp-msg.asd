
(cl:in-package :asdf)

(defsystem "spline_ipp-msg"
  :depends-on (:roslisp-msg-protocol :roslisp-utils )
  :components ((:file "_package")
    (:file "LRM" :depends-on ("_package_LRM"))
    (:file "_package_LRM" :depends-on ("_package"))
    (:file "SPL" :depends-on ("_package_SPL"))
    (:file "_package_SPL" :depends-on ("_package"))
  ))