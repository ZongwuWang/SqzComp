
#!/usr/bin/tclsh
set first_arg [lindex $argv 0]

set Design $first_arg

#check the boolean condition 
if { ${Design} == "encoder" } {
   #if condition is true then print the following 
   puts "a is less than 20"
} else {
   #if condition is false then print the following 
   puts "a is not less than 20"
}



