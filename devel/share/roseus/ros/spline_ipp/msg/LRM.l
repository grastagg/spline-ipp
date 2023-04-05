;; Auto-generated. Do not edit!


(when (boundp 'spline_ipp::LRM)
  (if (not (find-package "SPLINE_IPP"))
    (make-package "SPLINE_IPP"))
  (shadow 'LRM (find-package "SPLINE_IPP")))
(unless (find-package "SPLINE_IPP::LRM")
  (make-package "SPLINE_IPP::LRM"))

(in-package "ROS")
;;//! \htmlinclude LRM.msg.html


(defclass spline_ipp::LRM
  :super ros::object
  :slots (_current_st _light_reading ))

(defmethod spline_ipp::LRM
  (:init
   (&key
    ((:current_st __current_st) 0)
    ((:light_reading __light_reading) 0)
    )
   (send-super :init)
   (setq _current_st (round __current_st))
   (setq _light_reading (round __light_reading))
   self)
  (:current_st
   (&optional __current_st)
   (if __current_st (setq _current_st __current_st)) _current_st)
  (:light_reading
   (&optional __light_reading)
   (if __light_reading (setq _light_reading __light_reading)) _light_reading)
  (:serialization-length
   ()
   (+
    ;; int8 _current_st
    1
    ;; int16 _light_reading
    2
    ))
  (:serialize
   (&optional strm)
   (let ((s (if strm strm
              (make-string-output-stream (send self :serialization-length)))))
     ;; int8 _current_st
       (write-byte _current_st s)
     ;; int16 _light_reading
       (write-word _light_reading s)
     ;;
     (if (null strm) (get-output-stream-string s))))
  (:deserialize
   (buf &optional (ptr- 0))
   ;; int8 _current_st
     (setq _current_st (sys::peek buf ptr- :char)) (incf ptr- 1)
     (if (> _current_st 127) (setq _current_st (- _current_st 256)))
   ;; int16 _light_reading
     (setq _light_reading (sys::peek buf ptr- :short)) (incf ptr- 2)
   ;;
   self)
  )

(setf (get spline_ipp::LRM :md5sum-) "1be9638f07c9dd0a630e8ea24804c0a0")
(setf (get spline_ipp::LRM :datatype-) "spline_ipp/LRM")
(setf (get spline_ipp::LRM :definition-)
      "int8 current_st
int16 light_reading
")



(provide :spline_ipp/LRM "1be9638f07c9dd0a630e8ea24804c0a0")


