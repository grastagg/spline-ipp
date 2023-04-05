;; Auto-generated. Do not edit!


(when (boundp 'spline_ipp::SPL)
  (if (not (find-package "SPLINE_IPP"))
    (make-package "SPLINE_IPP"))
  (shadow 'SPL (find-package "SPLINE_IPP")))
(unless (find-package "SPLINE_IPP::SPL")
  (make-package "SPLINE_IPP::SPL"))

(in-package "ROS")
;;//! \htmlinclude SPL.msg.html


(defclass spline_ipp::SPL
  :super ros::object
  :slots (_spline_x _spline_y ))

(defmethod spline_ipp::SPL
  (:init
   (&key
    ((:spline_x __spline_x) (make-array 0 :initial-element 0.0 :element-type :float))
    ((:spline_y __spline_y) (make-array 0 :initial-element 0.0 :element-type :float))
    )
   (send-super :init)
   (setq _spline_x __spline_x)
   (setq _spline_y __spline_y)
   self)
  (:spline_x
   (&optional __spline_x)
   (if __spline_x (setq _spline_x __spline_x)) _spline_x)
  (:spline_y
   (&optional __spline_y)
   (if __spline_y (setq _spline_y __spline_y)) _spline_y)
  (:serialization-length
   ()
   (+
    ;; float64[] _spline_x
    (* 8    (length _spline_x)) 4
    ;; float64[] _spline_y
    (* 8    (length _spline_y)) 4
    ))
  (:serialize
   (&optional strm)
   (let ((s (if strm strm
              (make-string-output-stream (send self :serialization-length)))))
     ;; float64[] _spline_x
     (write-long (length _spline_x) s)
     (dotimes (i (length _spline_x))
       (sys::poke (elt _spline_x i) (send s :buffer) (send s :count) :double) (incf (stream-count s) 8)
       )
     ;; float64[] _spline_y
     (write-long (length _spline_y) s)
     (dotimes (i (length _spline_y))
       (sys::poke (elt _spline_y i) (send s :buffer) (send s :count) :double) (incf (stream-count s) 8)
       )
     ;;
     (if (null strm) (get-output-stream-string s))))
  (:deserialize
   (buf &optional (ptr- 0))
   ;; float64[] _spline_x
   (let (n)
     (setq n (sys::peek buf ptr- :integer)) (incf ptr- 4)
     (setq _spline_x (instantiate float-vector n))
     (dotimes (i n)
     (setf (elt _spline_x i) (sys::peek buf ptr- :double)) (incf ptr- 8)
     ))
   ;; float64[] _spline_y
   (let (n)
     (setq n (sys::peek buf ptr- :integer)) (incf ptr- 4)
     (setq _spline_y (instantiate float-vector n))
     (dotimes (i n)
     (setf (elt _spline_y i) (sys::peek buf ptr- :double)) (incf ptr- 8)
     ))
   ;;
   self)
  )

(setf (get spline_ipp::SPL :md5sum-) "b2e64d36c552371f760d9e430de526bc")
(setf (get spline_ipp::SPL :datatype-) "spline_ipp/SPL")
(setf (get spline_ipp::SPL :definition-)
      "
float64[] spline_x
float64[] spline_y
")



(provide :spline_ipp/SPL "b2e64d36c552371f760d9e430de526bc")


